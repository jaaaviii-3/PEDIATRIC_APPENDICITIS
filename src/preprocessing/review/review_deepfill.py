# We are going to run DeepFill through the same 4 images we saved in select_test_images.py in the last .csv we created.
from pathlib import Path
from shutil import copy2
import pandas as pd
import sys
import cv2
import torch
import numpy as np
import time
from types import SimpleNamespace

from src.common.paths import WORK_ROOT


project_dir = Path(__file__).resolve().parents[3]
selection_path = (project_dir / "data" / "prepared" / "deepfill_review_samples.csv")
samples = pd.read_csv(selection_path)
print("Selected images:", len(samples))
print("Patient IDs:", samples["patient_id"].tolist())
assert(samples["split"] == "train").all()

# We create temporary directories to save the images
test_dir = WORK_ROOT / "deepfill_review"
input_dir = test_dir / "input"
image_dir = test_dir / "images"
mask_dir = test_dir / "masks"
results_dir = test_dir / "results"
for folder in [input_dir, image_dir, mask_dir, results_dir]:
    folder.mkdir(parents=True, exist_ok=True)

# We iterate through the four images
for _, row in samples.iterrows():
    source_path = project_dir / row["image_path"]
    destination_path = input_dir / source_path.name
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if not str(destination_path).isascii():
        raise ValueError("NON Ascii destination path")
    copy2(source_path, destination_path)
    print("Copied", source_path.name)

# After having our four images in the temporary directories we now run the mask on all of them:
reference_dir = project_dir / "appendicitis_paper_reference"
sys.path.insert(0, str(reference_dir))
from DeepFill.cv_utils import prepare_inpainting
template_dir = test_dir / "patterns"
template_dir.mkdir(parents=True, exist_ok=True)
prepare_inpainting(
    image_dir=str(input_dir),
    test_dir=str(image_dir),
    mask_dir=str(mask_dir),
    template_dir=str(template_dir))
print("\n--- Multiple-image preparation ---")
print("Input images:", len(list(input_dir.iterdir())))
print("Prepared images:", len(list(image_dir.iterdir())))
print("Generated masks:", len(list(mask_dir.iterdir())))

# After generating the 4 masks we load the pretrained DeepFill model using the original architecture.
from DeepFill.network import GatedGenerator
checkpoint_path = (reference_dir / "DeepFill" / "pretrained_model" / "deepfillv2_WGAN_G_epoch40_batchsize4.pth")
opt = SimpleNamespace(in_channels = 4, out_channels = 3, latent_channels = 48, pad_type = "zero", activation = "elu", norm = "none")
model = GatedGenerator(opt)
checkpoint = torch.load(checkpoint_path, map_location = "cpu", weights_only = True)
model.load_state_dict(checkpoint)
model.eval()
model.context_attention.use_cuda = False
for _, row in samples.iterrows():
    patient_id = row["patient_id"]
    original_name = Path(row["image_path"]).name
    prepared_name = Path(original_name).stem + ".png"
    prepared_path = image_dir / prepared_name
    mask_path = mask_dir / prepared_name
    prepared = cv2.imread(str(prepared_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if prepared is None or mask is None:
        raise RuntimeError("Could not load prepared data")
    rgb_image = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
    image_tensor = torch.from_numpy(rgb_image.astype(np.float32) / 255.0).permute(2,0,1).unsqueeze(0)
    mask_tensor = torch.from_numpy(mask.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    assert image_tensor.shape == (1, 3, 512, 680)
    assert mask_tensor.shape == (1, 1, 512, 680)
    start_time = time.perf_counter()
    with torch.inference_mode():
        coarse_output, refined_output = model(image_tensor, mask_tensor)
        inpainted_image = (image_tensor * (1 - mask_tensor) + refined_output * mask_tensor)
    elapsed_time = time.perf_counter() - start_time
    result_rgb = (inpainted_image.squeeze(0).permute(1,2,0).clamp(0,1).cpu().numpy())
    result_uint8 = (result_rgb * 255).round().astype(np.uint8)
    result_bgr = cv2.cvtColor(result_uint8, cv2.COLOR_RGB2BGR)
    output_path = results_dir / (Path(original_name).stem + "_deepfilled.png")
    if not cv2.imwrite(str(output_path), result_bgr):
        raise RuntimeError ("Could not save result for patient")
    masked_percentage = 100 * cv2.countNonZero(mask) / mask.size

    print(f"\nPatient {patient_id}")
    print("Original image:", original_name)
    print(f"Masked area: {masked_percentage:.2f}%")
    print(f"Inference time: {elapsed_time:.2f} seconds")
    print("Result saved:", output_path.name)
# Final verification of the multi-image preprocessing experiment.
saved_images = list(results_dir.glob("*_deepfilled.png"))
print("\n--- DeepFill review summary ---")
print("Selected patients:", len(samples))
print("Saved reconstructed images:", len(saved_images))