from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "raw"
excel_path = data_dir / "app_data.xlsx"
test_path = data_dir / "test_set_codes.csv"

test_ids = set(pd.read_csv(test_path, header = None)[0].astype(int))
print("Original test identifiers:", len(test_ids))
df = pd.read_excel(excel_path, sheet_name = "All cases")
valid_ids = set(df.loc[df["Diagnosis"].isin(["appendicitis", "no appendicitis"]), "US_Number"].dropna().astype(int))
extensions = {".png", ".jpg", ".bmp", ".jpeg"}
images = [path for path in data_dir.rglob("*")
          if path.suffix.lower() in extensions]
image_ids = {int(path.name.split(".")[0]) for path in images if path.name.split(".")[0].isdigit()}

usable_ids = valid_ids & image_ids
test_usable_ids = usable_ids & test_ids
train_usable_ids = usable_ids - test_ids

print("\nPatients with images and valid diagnoses:", len(usable_ids))
print("Usable training patients:", len(train_usable_ids))
print("Usable test patients:", len(test_usable_ids))

print("\nTest IDs without usable patient records:")
print(sorted(test_ids - usable_ids))

# We have 578 patients with usable images and diagnosis. 
# The test partition given by the raw data contais 74 test patients but only 57 of them are usable.
# This is consistent with the 90/10% train-test split used in the original paper.
# We now need to see why is the amount of usable images different between our explorations and the original paper.

blacklist_path = data_dir / "multiple_in_one"
blacklist = {name.strip() for name in blacklist_path.read_text(encoding = "utf-8-sig").splitlines() if name.strip()}
print("\n Images in original blacklist:", len(blacklist))
usable_images = [path for path in images if int(path.name.split(".")[0]) in usable_ids]
exlcuded_images = [path for path in images if path.name in blacklist]
print("\n Images in usable dataset:", len(usable_images))
print("Blacklisted images in usable dataset:", len(exlcuded_images))
print("\n Blacklisted filenames:")
for path in exlcuded_images:
    print(path.name)
extracted_names = {path.name for path in images}
print("\n Blacklist entries not found in extracted images:")
print(sorted(blacklist - extracted_names))
# We see that every image in the blacklist is in our usable dataset so we need to eliminate them from our dataset.

# Check whether the suspicious IDs are in our usable cohort
for patient_id in [747, 833]:
    print(f"Patient {patient_id} usable:", patient_id in usable_ids)

def get_patient_id(path):
    identifier = path.name.split(".")[0]
    return int(identifier) if identifier.isdigit() else None


verified_images = [
    path for path in images
    if get_patient_id(path) in usable_ids
]
verified_exclusions = [
    path for path in verified_images
    if path.name in blacklist
]
print("\nVerified usable images:", len(verified_images))
print("Verified blacklist matches:", len(verified_exclusions))
print("Images remaining after exclusions:",
      len(verified_images) - len(verified_exclusions))

print("\nExcluded filenames:")
for path in verified_exclusions:
    print(path.name)

final_images = [
    path for path in verified_images
    if path.name not in blacklist
]

# The final number of images used is cthe result of deleting the blacklist images from our usable dataset.
print("\nFinal images:", len(final_images))

# We then make the train test split according to the papers methodology to check if the 90 / 10 % proportion is correct.
train_images = [
    path for path in final_images
    if get_patient_id(path) in train_usable_ids
]

test_images = [
    path for path in final_images
    if get_patient_id(path) in test_usable_ids
]
print("\nTraining images:", len(train_images))
print("Testing images:", len(test_images))
train_patient_ids = {get_patient_id(path) for path in train_images}
test_patient_ids = {get_patient_id(path) for path in test_images}

overlap = train_patient_ids & test_patient_ids

print("\nTraining patients:", len(train_patient_ids))
print("Testing patients:", len(test_patient_ids))
print("Overlapping patient IDs:", len(overlap))

assert len(overlap) == 0, "Data leakage detected!"

final_patient_ids = train_patient_ids | test_patient_ids

fully_excluded_ids = usable_ids - final_patient_ids

print("\nPatients without remaining images:")
print(sorted(fully_excluded_ids))
for patient_id in sorted(fully_excluded_ids):

    patient_images = [
        path.name for path in verified_images
        if get_patient_id(path) == patient_id
    ]

    print(f"\nPatient {patient_id}:")
    print("Original images:", patient_images)

    print(
        "All images blacklisted:",
        all(name in blacklist for name in patient_images)
    )

diagnosis_map = (
    df.dropna(subset=["US_Number"])
      .set_index("US_Number")["Diagnosis"]
      .to_dict()
)
records = []

for path in final_images:

    patient_id = get_patient_id(path)

    records.append({
        "patient_id": patient_id,
        "image_path": path.relative_to(project_dir).as_posix(),
        "diagnosis": diagnosis_map[patient_id],
        "split": "test" if patient_id in test_patient_ids else "train"
    })

# We create a csv file where our final dataset selection is saved. Patients and images are saved so that we can then access this manifest to preprocess the images.
manifest = pd.DataFrame(records)
output_dir = project_dir / "data" / "prepared"
output_dir.mkdir(parents=True, exist_ok=True)

manifest.to_csv(output_dir / "image_manifest.csv", index=False)
print("\nFinal dataset summary:")
print(manifest.groupby("split").agg(
    images=("image_path", "count"),
    patients=("patient_id", "nunique")
))

print("\nMissing diagnoses:", manifest["diagnosis"].isna().sum())

# =============================================================================
# CONCLUSION — DATASET PREPARATION
# =============================================================================
# The original dataset contains 2,097 ultrasound images and 782 clinical
# records. After matching image identifiers with patient records and excluding
# cases without a valid diagnosis, we obtained 1,721 images from 578 patients.
#
# Following the original paper's methodology, we applied the provided image
# blacklist. Of the 21 blacklisted images, 16 belonged to our selected cohort.
# Their exclusion also removed Patient 14, since both of their available images
# were blacklisted.
#
# The final dataset contains 1,705 images from 577 patients, divided into:
#   - Training: 1,513 images from 520 patients.
#   - Testing:    192 images from 57 patients.
#
# The split follows the original test-set identifiers, with no patient overlap
# between training and testing, preventing patient-level data leakage.
#
# The original paper reports 1,709 images from 579 patients. The remaining
# discrepancy has not yet been explained and will be documented.
#
# The dataset selection is now complete and ready for image preprocessing,
# following the original methodology: annotation removal, cropping and
# zero-padding to 400x400, CLAHE, and pixel intensity normalization.
# =============================================================================