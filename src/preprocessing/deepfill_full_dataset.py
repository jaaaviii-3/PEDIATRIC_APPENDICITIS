from pathlib import Path
import pandas as pd
import torch
import sys
from types import SimpleNamespace
from shutil import copy2
import cv2
import numpy as np
import time

from src.common.paths import WORK_ROOT

# We first load the images from our manifest and check that there are no missing images before performing the DeepFill preprocessing
project_dir = Path(__file__).resolve().parents[2]
manifest_path = (project_dir / "data" / "prepared" / "image_manifest.csv")
manifest = pd.read_csv(manifest_path)
print("\n--- Full dataset information ---")
print("Total images:", len(manifest))
print("Unique patients:", manifest["patient_id"].nunique())
print("Train images:", (manifest["split"] == "train").sum())
print("Test images:", (manifest["split"] == "test").sum())

missing_images = []
for image_path in manifest["image_path"]:
    full_path = project_dir / image_path
    if not full_path.is_file():
        missing_images.append(image_path)
print("\n File verification")
print("Missing images:", len(missing_images))
if missing_images:
    raise FileNotFoundError(f"{len(missing_images)} images could not be found")

# We create a new directory for the preprocessing images
work_dir = WORK_ROOT / "deepfill_full_work"
input_dir = work_dir / "input"
image_dir = work_dir / "images"
mask_dir = work_dir / "masks"
temp_result_dir = work_dir / "results"
template_dir = work_dir / "patterns"
output_dir = (project_dir / "data" / "processed" / "deepfill") # The processed images will be stored inside the project, not in the temporary directory created before.
for folder in [input_dir, image_dir, mask_dir, temp_result_dir, template_dir, output_dir]:
    folder.mkdir(parents = True, exist_ok = True)
print("\n Directories created")
print("Temporary directory:", work_dir)
print("Output directory:", output_dir)

# Once we have checked that the upload was correct we can load the DeepFill pretrained model
reference_dir = project_dir / "appendicitis_paper_reference"
sys.path.insert(0, str(reference_dir))
from DeepFill.network import GatedGenerator
checkpoint_path = (reference_dir / "DeepFill" / "pretrained_model" / "deepfillv2_WGAN_G_epoch40_batchsize4.pth")
if not checkpoint_path.is_file():
    raise FileNotFoundError(checkpoint_path)
opt = SimpleNamespace(in_channels = 4, out_channels = 3, latent_channels = 48, pad_type = "zero", activation = "elu", norm = "none")
model = GatedGenerator(opt)
checkpoint = torch.load(checkpoint_path, map_location = "cpu", weights_only = True)
model.load_state_dict(checkpoint)
model.eval()
model.context_attention.use_cuda = False
print("\n--- DeepFill model verification ---")
print("Checkpoint loaded:", checkpoint_path.name)
print("Model device:", next(model.parameters()).device)
print("Model in evaluation mode:", not model.training)
print("Contextual attention uses CUDA:", model.context_attention.use_cuda)

# Once we have loaded the images and the model we can now go for the processing loop. We just load the model once and then pass it through every image.
# We will make the loop so that it stops when some image fails but can be continued from the crashing point to avoid reprocessing the successful images.
from DeepFill.cv_utils import prepare_inpainting
log_path = project_dir / "data" / "processed" / "deepfill_processing_log.csv"
processed_manifest_path = project_dir / "data" / "processed" / "deepfill_manifest.csv"
RUN_LIMIT = 300 # To process the whole dataset

# We clear all temporary folders so that we dont mix images between iterations
def clear_temp_folder(folder : Path):
    for item in folder.iterdir():
        if item.is_file():
            item.unlink()

# We load previous processing logs to make the process resumable
if log_path.is_file():
    previous_log = pd.read_csv(log_path)

    completed_images = set()

    for _, record in previous_log.iterrows():
        if record["status"] == "success":
            output_name = record["output_filename"]

            if pd.notna(output_name):
                expected_file = output_dir / str(output_name)

                if expected_file.is_file():
                    completed_images.add(record["image_path"])
else:
    previous_log = pd.DataFrame()
    completed_images = set()

print("\n--- Resume information ---")
print("Already completed images:", len(completed_images))

# We check for pending images and process them in case it is needed

# =============================================================================
# PROCESS ALL PENDING IMAGES WITH DEEPFILL
# =============================================================================

# Identify images that have not yet been successfully processed.
pending_manifest = manifest[
    ~manifest["image_path"].isin(completed_images)
].copy()

# Process only a limited number of images during testing.
if RUN_LIMIT is not None:
    pending_manifest = pending_manifest.head(RUN_LIMIT)

print("\nImages pending in this run:", len(pending_manifest))

# Process each image individually, using the model loaded previously.
for number, (idx, row) in enumerate(pending_manifest.iterrows(), start=1):

    source_path = project_dir / row["image_path"]
    patient_id = row["patient_id"]

    # Use a unique ASCII-only working name.
    # The original image path remains recorded in the manifest and log.
    working_stem = f"img_{idx:05d}"

    prepared_name = working_stem + ".png"
    output_filename = working_stem + "_deepfilled.png"

    final_output_path = output_dir / output_filename
    temp_output_path = temp_result_dir / output_filename

    print(f"\n--- Image {number}/{len(pending_manifest)} ---")
    print("Patient:", patient_id)
    print("Original image:", source_path.name)

    start_total = time.perf_counter()

    try:
        # Clear temporary files from the previous iteration.
        clear_temp_folder(input_dir)
        clear_temp_folder(image_dir)
        clear_temp_folder(mask_dir)
        clear_temp_folder(temp_result_dir)

        # Copy the original image using an ASCII-only filename.
        copied_path = input_dir / (
            working_stem + source_path.suffix.lower()
        )

        copy2(source_path, copied_path)

        # Generate the prepared image and annotation mask.
        prepare_inpainting(
            image_dir=str(input_dir),
            test_dir=str(image_dir),
            mask_dir=str(mask_dir),
            template_dir=str(template_dir),
            verbose=0
        )

        prepared_path = image_dir / prepared_name
        mask_path = mask_dir / prepared_name

        # Load the prepared image and mask.
        prepared = cv2.imread(str(prepared_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if prepared is None or mask is None:
            raise RuntimeError(
                "Prepared image or annotation mask could not be loaded."
            )

        # Convert the prepared image from BGR to normalized RGB.
        rgb_image = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)

        image_tensor = torch.from_numpy(
            rgb_image.astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0)

        # Convert the annotation mask into a tensor.
        mask_tensor = torch.from_numpy(
            mask.astype(np.float32) / 255.0
        ).unsqueeze(0).unsqueeze(0)

        # Verify the expected input dimensions.
        if image_tensor.shape != (1, 3, 512, 680):
            raise RuntimeError(
                f"Unexpected image shape: {image_tensor.shape}"
            )

        if mask_tensor.shape != (1, 1, 512, 680):
            raise RuntimeError(
                f"Unexpected mask shape: {mask_tensor.shape}"
            )

        # Run the pretrained DeepFill network.
        start_inference = time.perf_counter()

        with torch.inference_mode():
            coarse_output, refined_output = model(
                image_tensor, mask_tensor
            )

            # Reconstruct masked pixels and preserve unmasked pixels.
            inpainted_image = (
                image_tensor * (1 - mask_tensor)
                + refined_output * mask_tensor
            )

        inference_time = time.perf_counter() - start_inference

        # Convert the reconstructed tensor to a NumPy image.
        result_rgb = (
            inpainted_image
            .squeeze(0)
            .permute(1, 2, 0)
            .clamp(0, 1)
            .cpu()
            .numpy()
        )

        result_uint8 = (
            result_rgb * 255
        ).round().astype(np.uint8)

        result_bgr = cv2.cvtColor(
            result_uint8, cv2.COLOR_RGB2BGR
        )

        # Save the image to the temporary ASCII-only folder.
        saved = cv2.imwrite(
            str(temp_output_path), result_bgr
        )

        if not saved:
            raise RuntimeError(
                "OpenCV could not save the reconstructed image."
            )

        # Copy the completed image into our project directory.
        copy2(temp_output_path, final_output_path)

        if not final_output_path.is_file():
            raise RuntimeError(
                "The reconstructed image was not copied successfully."
            )

        # Calculate quality-control statistics.
        masked_percentage = (
            100 * cv2.countNonZero(mask) / mask.size
        )

        total_time = time.perf_counter() - start_total

        # Record a successful processing operation.
        log_row = {
            "image_path": row["image_path"],
            "patient_id": patient_id,
            "diagnosis": row["diagnosis"],
            "split": row["split"],
            "output_filename": output_filename,
            "masked_percentage": masked_percentage,
            "inference_time_sec": inference_time,
            "total_time_sec": total_time,
            "status": "success",
            "error_message": ""
        }

        print("Status: SUCCESS")
        print(f"Masked area: {masked_percentage:.2f}%")
        print(f"Inference time: {inference_time:.2f} seconds")
        print("Saved:", output_filename)

    except Exception as e:

        # A failure is logged separately from a successful operation.
        # This prevents using variables that may not exist yet.
        total_time = time.perf_counter() - start_total

        log_row = {
            "image_path": row["image_path"],
            "patient_id": patient_id,
            "diagnosis": row["diagnosis"],
            "split": row["split"],
            "output_filename": "",
            "masked_percentage": np.nan,
            "inference_time_sec": np.nan,
            "total_time_sec": total_time,
            "status": "failed",
            "error_message": str(e)
        }

        print("Status: FAILED")
        print("Error:", e)

    # Save the result immediately, whether successful or failed.
    # This enables resuming an interrupted run.
    pd.DataFrame([log_row]).to_csv(log_path, mode="a", header=not log_path.is_file(), index=False)
# Once the DeepFill is completed we can write a new manifest for the total preprocessing
if log_path.is_file():
    processing_log = pd.read_csv(log_path)

    success_log = (
        processing_log[processing_log["status"] == "success"]
        .drop_duplicates(subset="image_path", keep="last")
        .copy()
    )

    success_log["deepfill_path"] = (
        "data/processed/deepfill/" + success_log["output_filename"]
    )

    deepfill_manifest = manifest.merge(
        success_log[
            [
                "image_path",
                "output_filename",
                "deepfill_path",
                "masked_percentage",
                "inference_time_sec",
                "status"
            ]
        ],
        on="image_path",
        how="left"
    )

    deepfill_manifest.to_csv(processed_manifest_path, index=False)

    print("\n--- Final DeepFill summary ---")
    print("Original manifest images:", len(manifest))
    print("Successful DeepFill images:", len(success_log))
    print("Failed DeepFill images:",
          (processing_log["status"] == "failed").sum())
    print("Processing log saved to:", log_path)
    print("DeepFill manifest saved to:", processed_manifest_path)

