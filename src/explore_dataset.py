from pathlib import Path
import pandas as pd
from zipfile import ZipFile

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "raw"
excel_path = data_dir / "app_data.xlsx"

image_extensions = (".png", ".bmp", ".jpg", ".jpeg")
images = sorted([
    file for file in data_dir.rglob("*")
    if file.suffix.lower() in image_extensions
])

workook = pd.ExcelFile(excel_path)
print("\n Excel sheets:")
print(workook.sheet_names)

df = pd.read_excel(workook, sheet_name="All cases")
print("Dataframe shape:", df.shape)
print("\n Column names")
for column in df.columns:
    print(column)
print("Column types:", df.dtypes)

# We have three types of variables:
# Diagnosis
# Medical concepts for our CBM
# Image identifiers to associate patients with their images
# We checkfirst for class imbalance 
print("\n Diagnosis distribution:")
print(df["Diagnosis"].value_counts(dropna=False))

# There is more recors with positive diagnosis than negative so we have some class imbalance.
#We now check how much images are per patient to see ow can we link them for our CNN not to present data leakage.
print("\nRecords with US_Number:")
print(df["US_Number"].notna().sum())

print("\nUnique ultrasound identifiers:")
print(df["US_Number"].nunique())

# We have 760 records with US_Number and 760 unique US_Number so we need to link the 2097 images with the 760 patients.
# We now run the part to extract the identifiers from the file names and compare them with the identifiers from the Excel file.
image_ids = set()
for image in images:
    identifier = image.name.split(".")[0]

    if identifier.isdigit():
        image_ids.add(int(identifier))
print("\nUnique image identifiers:", len(image_ids))
patient_ids = set(df["US_Number"].dropna().astype(int))
matching_ids = image_ids.intersection(patient_ids)
print("\nMatching identifiers:", len(matching_ids))
print("Image IDs without matching records:",
      sorted(image_ids - patient_ids)[:15])
print("Patient IDs without matching images:",
      len(patient_ids - image_ids))

# We have 579 matching identifiers between the images and the patient records. This means that there are 579 patients with corresponding images in the dataset. 
# The original study used 579 patients instead of the avaliable 760 and  1709 ultrasound images so we need to check how many images those 579 matching label have refered to to see if this was the reason why they used 579 instead of 760 images.
matched_images = []
for image in images:
    identifier = image.name.split(".")[0]
    if identifier.isdigit():
        patient_id = int(identifier)
        if patient_id in matching_ids:
            matched_images.append(image)

print("\nImages with matching patient records:", len(matched_images))
print("Images without matching patient records:", len(images) - len(matched_images))

# We have 1727 images associated with their identifiers.
# We need to check how diagnosisi distribution its across this identifiers to see if they are valid for classification.
matched_patients = df[df["US_Number"].isin(matching_ids)].copy()
print("\nDiagnosis distribution of matched patients:")
print(matched_patients["Diagnosis"].value_counts(dropna=False))

# We alaso check the images that have valid diagnosis values associated.
valid_ids = set(
    matched_patients.loc[
        matched_patients["Diagnosis"].notna(),
        "US_Number"
    ].astype(int)
)

valid_images = [
    image for image in matched_images
    if int(image.name.split(".")[0]) in valid_ids
]

print("\nPatients with valid diagnoses:", len(valid_ids))
print("Images with valid diagnoses:", len(valid_images))

# Conclusion:
# 578 with valid diagnoses and identifiers
# 1721 images associated to these patients
# These numbers differ a bit from th original studio.