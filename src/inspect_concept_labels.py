
from pathlib import Path
import pandas as pd

# =============================================================================
# STEP 13.25 — INSPECT CLINICAL CONCEPT LABELS
# =============================================================================

project_dir = Path(__file__).resolve().parent.parent
# Load the model manifest containing our train, val and test partitions.
manifest_path = (project_dir / "data" / "processed" / "model_manifest.csv")
manifest = pd.read_csv(manifest_path)
# Define the nine ultrasound concepts selected for our CBM.
concept_columns = [
    "Appendix_on_US",
    "Free_Fluids",
    "Appendix_Wall_Layers",
    "Target_Sign",
    "Surrounding_Tissue_Reaction",
    "Pathological_Lymph_Nodes",
    "Bowel_Wall_Thickening",
    "Coprostasis",
    "Meteorism"
]

print("\n--- Model dataset ---")
print("Images:", len(manifest))
print("Patients:", manifest["patient_id"].nunique())

# =============================================================================
# 1. LOCATE THE ORIGINAL CLINICAL EXCEL FILE
# =============================================================================

# Search for the original app_data.xlsx file in the project.
excel_files = [
    path for path in project_dir.rglob("*.xlsx")
    if path.name.lower() == "app_data.xlsx"
]

print("\n--- Clinical dataset ---")
print("Matching Excel files:", len(excel_files))

if len(excel_files) != 1:
    print("Files found:", excel_files)
    raise RuntimeError(
        "Expected exactly one app_data.xlsx file. "
        "Check its location or specify the correct path."
    )

excel_path = excel_files[0]

clinical_data = pd.read_excel(excel_path)

print("Excel file:", excel_path.name)
print("Clinical records:", len(clinical_data))
print("Columns:", len(clinical_data.columns))

# =============================================================================
# 2. VERIFY THE CONCEPT COLUMNS
# =============================================================================

required_columns = ["US_Number"] + concept_columns

missing_columns = [
    column for column in required_columns
    if column not in clinical_data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing clinical columns: {missing_columns}"
    )

print("\nAll nine clinical concepts found.")

# =============================================================================
# 3. MATCH CLINICAL PATIENTS TO THE IMAGE DATASET
# =============================================================================

# Convert patient identifiers to numeric values.
clinical_data["US_Number"] = pd.to_numeric(
    clinical_data["US_Number"],
    errors="coerce"
)

patient_ids = set(manifest["patient_id"].astype(int))

matched_clinical = clinical_data[
    clinical_data["US_Number"].isin(patient_ids)
].copy()

print("\n--- Patient matching ---")
print("Patients in image dataset:", len(patient_ids))
print(
    "Matched clinical patients:",
    matched_clinical["US_Number"].nunique()
)

# Check whether the clinical file contains multiple rows per patient.
duplicate_ids = matched_clinical[
    matched_clinical["US_Number"].duplicated(keep=False)
]

print("Duplicate clinical rows:", len(duplicate_ids))

# =============================================================================
# 4. INSPECT THE ACTUAL VALUES OF EACH CONCEPT
# =============================================================================

# We inspect the existing values before converting them to binary labels.
# Missing values, unknown categories and clinical states must be
# handled explicitly rather than assuming all concepts are yes/no.

for concept in concept_columns:

    print(f"\n--- {concept} ---")

    print(
        matched_clinical[concept]
        .value_counts(dropna=False)
        .to_string()
    )

print("\nClinical concept inspection completed.")

# =============================================================================
# STEP 13.25 — ENCODE THE NINE CLINICAL CONCEPTS
# =============================================================================

# We use binary encoding for our CBM:
#   1 = finding present
#   0 = finding absent
#
# Missing clinical values are also encoded as zero for this experiment.
# We separately record which observations were originally missing.

# Create a patient-level table containing only the selected patients.
patient_concepts = matched_clinical[
    ["US_Number"] + concept_columns
].copy()

# Rename the patient identifier to match our image manifest.
patient_concepts = patient_concepts.rename(
    columns={"US_Number": "patient_id"}
)

patient_concepts["patient_id"] = (
    patient_concepts["patient_id"].astype(int)
)

# Define the binary encodings.
binary_mapping = {
    "yes": 1,
    "no": 0
}

# The Appendix_Wall_Layers column has additional categorical values.
wall_layers_mapping = {
    "intact": 0,
    "no": 0,
    "raised": 1,
    "partially raised": 1,
    "upset": 1,
    "yes": 1
}

# Encode every clinical concept.
for concept in concept_columns:

    # Standardize text to lowercase and remove surrounding spaces.
    values = (
        patient_concepts[concept]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Preserve whether the original clinical observation was available.
    patient_concepts[f"{concept}_observed"] = (
        values.notna().astype(int)
    )

    # Select the appropriate mapping.
    if concept == "Appendix_Wall_Layers":
        mapping = wall_layers_mapping
    else:
        mapping = binary_mapping

    # Check for unexpected categories before encoding.
    unexpected = set(values.dropna().unique()) - set(mapping)

    if unexpected:
        raise ValueError(
            f"Unexpected values in {concept}: {unexpected}"
        )

    # Convert categories to binary values.
    # Missing values are encoded as zero.
    patient_concepts[concept] = (
        values.map(mapping)
        .fillna(0)
        .astype(int)
    )

print("\n--- Concept encoding completed ---")

for concept in concept_columns:
    print(
        f"{concept}: "
        f"Positive = {(patient_concepts[concept] == 1).sum()}, "
        f"Zero = {(patient_concepts[concept] == 0).sum()}, "
        f"Originally missing = "
        f"{(patient_concepts[f'{concept}_observed'] == 0).sum()}"
    )


# =============================================================================
# STEP 13.26 — CONNECT CONCEPT LABELS TO OUR IMAGE DATASET
# =============================================================================

# Our clinical concepts are stored at patient level.
# Every image from the same patient receives the same concept vector.

# Verify that each clinical patient appears only once.
assert patient_concepts["patient_id"].is_unique

# Merge the patient concepts with our model manifest.
model_manifest = manifest.copy()

model_manifest["patient_id"] = (
    model_manifest["patient_id"].astype(int)
)

model_manifest = model_manifest.merge(
    patient_concepts,
    on="patient_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

# Verify that all 1,705 images have matching clinical records.
assert len(model_manifest) == 1705
assert (model_manifest["_merge"] == "both").all()

model_manifest = model_manifest.drop(columns=["_merge"])

# Verify that all concepts contain only binary values.
for concept in concept_columns:
    assert model_manifest[concept].isin([0, 1]).all()

# Save a new manifest without overwriting our previous one.
output_path = (
    project_dir / "data" / "processed"
    / "model_manifest_with_concepts.csv"
)

model_manifest.to_csv(output_path, index=False)

# Save the patient-level concept table as well.
concept_path = (
    project_dir / "data" / "processed"
    / "patient_concept_labels.csv"
)

patient_concepts.to_csv(concept_path, index=False)

print("\n--- Final model dataset verification ---")
print("Total images:", len(model_manifest))
print("Unique patients:", model_manifest["patient_id"].nunique())
print("Clinical concepts:", len(concept_columns))

print("\nDataset partitions:")
print(model_manifest["split"].value_counts())

print("\nConcept values:")
print(model_manifest[concept_columns].head())

print("\nModel manifest saved:", output_path)
print("Patient concepts saved:", concept_path)
