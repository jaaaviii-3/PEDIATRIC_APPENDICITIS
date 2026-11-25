
from pathlib import Path
import pandas as pd

# =============================================================================
# STEP 13.24 — CREATE PATIENT-LEVEL TRAIN / VALIDATION / TEST SPLITS
# =============================================================================

project_dir = Path(__file__).resolve().parent.parent

# Load the completed image preprocessing manifest.
manifest_path = (project_dir / "data" / "processed" / "cropped_manifest.csv")
manifest = pd.read_csv(manifest_path)
print("\n--- Original dataset ---")
print("Images:", len(manifest))
print("Patients:", manifest["patient_id"].nunique())

# =============================================================================
# 1. BUILD A PATIENT-LEVEL TABLE
# =============================================================================

# Each patient must have only one diagnosis and one original split.
# Removing duplicates ensures patients with several ultrasound images
# do not have a higher probability of entering validation.

patient_table = manifest[["patient_id", "diagnosis", "split"]].drop_duplicates()

assert patient_table["patient_id"].is_unique, ("Some patients have conflicting diagnoses or split assignments.")

training_patients = patient_table[patient_table["split"] == "train"]

# =============================================================================
# 2. SELECT VALIDATION PATIENTS
# =============================================================================

# Reserve approximately 15% of training patients for validation.
# We sample separately within each diagnostic class.
# random_state=42 makes the selection reproducible.

validation_ids = set()

for diagnosis, group in training_patients.groupby("diagnosis"):

    n_validation = max(1, round(0.15 * len(group)))
    selected = group.sample(n=n_validation, random_state=42)
    validation_ids.update(selected["patient_id"].tolist())

# =============================================================================
# 3. ASSIGN THE NEW SPLITS TO EVERY IMAGE
# =============================================================================

model_manifest = manifest.copy()

# Change only selected training patients to validation.
# The original test partition is never modified.
validation_mask = ((model_manifest["split"] == "train")& model_manifest["patient_id"].isin(validation_ids))
model_manifest.loc[validation_mask, "split"] = "val"

# =============================================================================
# 4. VERIFY THAT THERE IS NO PATIENT LEAKAGE
# =============================================================================

patient_split_count = (model_manifest.groupby("patient_id")["split"].nunique())
assert (patient_split_count == 1).all(), ("Patient leakage detected between partitions.")
# Verify that the original test images remain in the test split.
original_test_mask = manifest["split"] == "test"
assert (model_manifest.loc[original_test_mask, "split"] == "test").all(), "The original test partition was modified."

# =============================================================================
# 5. SAVE THE SHARED MANIFEST
# =============================================================================

output_path = (project_dir / "data" / "processed" / "model_manifest.csv")
model_manifest.to_csv(output_path, index=False)
print("\n--- Final dataset partitions ---")
for split in ["train", "val", "test"]:

    subset = model_manifest[model_manifest["split"] == split]

    print(f"\n{split.upper()}")
    print("Images:", len(subset))
    print("Patients:", subset["patient_id"].nunique())
    print("Diagnosis distribution (patients):")

    print(
        subset[["patient_id", "diagnosis"]]
        .drop_duplicates()["diagnosis"]
        .value_counts()
    )

print("\nTotal images:", len(model_manifest))
print("Total patients:", model_manifest["patient_id"].nunique())
print("Patient leakage:", (patient_split_count > 1).sum())
print("Manifest saved:", output_path)
