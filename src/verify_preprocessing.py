from pathlib import Path
import pandas as pd
import torch

# Import our common preprocessing function.
from image_loader import load_model_image


# =============================================================================
# STEP 13.23 — VERIFY THE COMPLETE PREPROCESSED DATASET
# =============================================================================

project_dir = Path(__file__).resolve().parent.parent
manifest_path = (project_dir / "data" / "processed" / "cropped_manifest.csv")
manifest = pd.read_csv(manifest_path)
print("\n--- Dataset information ---")
print("Total images:", len(manifest))
print("Unique patients:", manifest["patient_id"].nunique())
print("Training images:", (manifest["split"] == "train").sum())
print("Test images:", (manifest["split"] == "test").sum())


# =============================================================================
# VERIFY PATIENT-LEVEL SEPARATION
# =============================================================================

train_patients = set(manifest.loc[manifest["split"] == "train", "patient_id"])
test_patients = set(manifest.loc[manifest["split"] == "test", "patient_id"])
overlap = train_patients.intersection(test_patients)
print("\n--- Patient-level separation ---")
print("Training patients:", len(train_patients))
print("Test patients:", len(test_patients))
print("Overlapping patients:", len(overlap))
assert len(overlap) == 0, "Patient leakage detected!"


# =============================================================================
# VERIFY EACH IMAGE
# =============================================================================

# Every ultrasound image must produce a float32 PyTorch tensor
# with shape (3, 400, 400) and finite numerical values.

successful = 0
errors = []

for index, row in manifest.iterrows():

    image_path = project_dir / row["cropped_path"]

    try:
        image_tensor = load_model_image(image_path)

        if image_tensor.shape != (3, 400, 400):
            raise ValueError("Incorrect tensor dimensions")

        if image_tensor.dtype != torch.float32:
            raise ValueError("Incorrect tensor data type")

        if not torch.isfinite(image_tensor).all().item():
            raise ValueError("Tensor contains NaN or infinite values")

        successful += 1

    except Exception as e:
        errors.append({
            "patient_id": row["patient_id"],
            "image_path": row["cropped_path"],
            "error": str(e)
        })

    if (index + 1) % 200 == 0:
        print(f"Checked {index + 1}/{len(manifest)} images")


# =============================================================================
# FINAL VERIFICATION
# =============================================================================

print("\n--- Final preprocessing verification ---")
print("Images checked:", len(manifest))
print("Successfully loaded:", successful)
print("Failed images:", len(errors))

if errors:
    print("\nImages requiring inspection:")
    for error in errors[:10]:
        print(error)

assert successful == len(manifest), "Dataset verification failed"

print("\nAll images are ready for the CNN and CBM!")