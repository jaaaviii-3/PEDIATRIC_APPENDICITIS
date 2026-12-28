
from pathlib import Path
from shutil import copy2
import sys
import pandas as pd
import cv2
import numpy as np
import time

from src.common.paths import WORK_ROOT

# =============================================================================
# CROP AND PAD THE COMPLETE DEEPFILL DATASET
# =============================================================================

# We have successfully reconstructed 1,705 ultrasound images using DeepFill.
# Now we crop and pad each image to 400 x 400 pixels, following the original
# methodology provided by the researchers.
#
# The original DeepFill images will remain unchanged.

project_dir = Path(__file__).resolve().parents[2]
manifest_path = (project_dir / "data" / "processed" / "deepfill_manifest.csv")
manifest = pd.read_csv(manifest_path)
print("\n--- DeepFill dataset ---")
print("Total images:", len(manifest))
print("Successful reconstructions:", (manifest["status"] == "success").sum())

# We only proceed if the DeepFill preprocessing was completed successfully.
if len(manifest) != 1705 or not (manifest["status"] == "success").all():
    raise RuntimeError("DeepFill dataset is incomplete.")


# =============================================================================
# IMPORT THE ORIGINAL CROPPING FUNCTIONS
# =============================================================================

reference_dir = project_dir / "appendicitis_paper_reference"
sys.path.insert(0, str(reference_dir))
from datasets.preprocessing import (
    find_boundary,
    crop_image,
    FOREGROUND_THRESHOLD,
    SHADE_THRESHOLD,
    TARGET_DIMS
)
print("\n--- Cropping configuration ---")
print("Foreground threshold:", FOREGROUND_THRESHOLD)
print("Shade threshold:", SHADE_THRESHOLD)
print("Target dimensions:", TARGET_DIMS)

# These are the values used in the original paper implementation:
# TARGET_DIMS = (400, 400)
# padding = "constant"
# no_black_triangles = False


# =============================================================================
# CREATE THE OUTPUT DIRECTORIES
# =============================================================================

# We use an ASCII-only temporary folder for OpenCV compatibility.
work_dir = WORK_ROOT / "crop_full_work"
# The final images will be stored in our project directory.
output_dir = project_dir / "data" / "processed" / "cropped"

manifest_output_path = (project_dir / "data" / "processed" / "cropped_manifest.csv")

work_dir.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

# Temporary files used by the original OpenCV-based functions.
temp_input_path = work_dir / "sample.png"
temp_output_path = work_dir / "cropped.png"


# =============================================================================
# PROCESS ALL IMAGES
# =============================================================================

# Set RUN_LIMIT = None to process the complete dataset.
# Successful outputs are skipped automatically on later executions.
RUN_LIMIT = None

records = []
processed_count = 0
existing_count = 0
failed_count = 0

start_total = time.perf_counter()

# Check whether a cropped image already exists and is valid.
def valid_cropped_image(path):
    if not path.is_file():
        return False

    try:
        image_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_GRAYSCALE)
        return image is not None and image.shape == (400, 400)
    except Exception:
        return False


for index, (_, row) in enumerate(manifest.iterrows()):

    if RUN_LIMIT is not None and index >= RUN_LIMIT:
        break

    source_path = project_dir / row["deepfill_path"]

    # Preserve the unique name assigned during DeepFill processing.
    output_filename = Path(row["deepfill_path"]).name

    final_output_path = output_dir / output_filename

    # Create a new manifest record while preserving the patient information.
    record = row.to_dict()

    record["cropped_path"] = ("data/processed/cropped/" + output_filename)
    record["crop_status"] = ""
    record["crop_error"] = ""

    try:
        # Skip images that were already processed successfully.
        if valid_cropped_image(final_output_path):
            existing_count += 1
            record["crop_status"] = "success"
            records.append(record)
            continue

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        # Copy the reconstructed image to the ASCII-only temporary folder.
        copy2(source_path, temp_input_path)

        # Detect the ultrasound foreground boundaries.
        boundaries = find_boundary(
            str(temp_input_path),
            FOREGROUND_THRESHOLD,
            SHADE_THRESHOLD,
            no_black_triangles=False
        )
        top, bottom, left, right = boundaries
        # Check that the detected boundaries are valid.
        if not (0 <= top < bottom <= 512 and 0 <= left < right <= 680):
            raise RuntimeError(f"Invalid detected boundaries: {boundaries}")

        # Apply the researchers' original crop/pad operation.
        cropped_image = crop_image(
            image_file=str(temp_input_path),
            boundaries=boundaries,
            output_size=TARGET_DIMS,
            padding="constant"
        )

        # Verify the final dimensions.
        if cropped_image.shape != (400, 400):
            raise RuntimeError(f"Unexpected image shape: {cropped_image.shape}")

        # Save to the temporary directory first.
        saved = cv2.imwrite(str(temp_output_path), cropped_image)

        if not saved:
            raise RuntimeError("Could not save cropped image.")

        # Copy the image into the project directory.
        copy2(temp_output_path, final_output_path)
        record["crop_status"] = "success"
        processed_count += 1

        if processed_count <= 5 or processed_count % 50 == 0:
            print(
                f"Processed {processed_count} new images | "
                f"Patient {row['patient_id']} | "
                f"Shape: {cropped_image.shape}"
            )

    except Exception as e:
        failed_count += 1

        record["cropped_path"] = ""
        record["crop_status"] = "failed"
        record["crop_error"] = str(e)

        print(f"FAILED: {source_path.name}")
        print("Reason:", e)

    records.append(record)


# =============================================================================
# GENERATE THE UPDATED MANIFEST
# =============================================================================

# The new manifest preserves all original patient IDs, diagnoses and splits,
# and adds the path to each cropped ultrasound image.

cropped_manifest = pd.DataFrame(records)
cropped_manifest.to_csv(manifest_output_path, index=False)

elapsed_time = time.perf_counter() - start_total

print("\n--- Final cropping summary ---")
print("Images considered:", len(cropped_manifest))
print("New images processed:", processed_count)
print("Previously completed images:", existing_count)
print("Failed images:", failed_count)
print(
    "Successful images:",
    (cropped_manifest["crop_status"] == "success").sum()
)
print(f"Total execution time: {elapsed_time:.2f} seconds")
print("Updated manifest:", manifest_output_path)
print("Output directory:", output_dir)
