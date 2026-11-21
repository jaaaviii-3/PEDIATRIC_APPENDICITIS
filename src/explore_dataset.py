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
# 578 patients with valid diagnoses and identifiers
# 1721 images associated to these patients
# These numbers differ a bit from the original study (579 and 1709).
# 9 medical concepts to investigate for our CBM.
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
valid_patients = matched_patients[matched_patients["Diagnosis"].notna()].copy()
print("Patients being analyzed:", len(valid_patients))

# We need to see if every patient has valid avlues for the 9 mediacal concepts we are going to use in our CBM.
concept_summary = valid_patients[concept_columns].agg(["count", "nunique"]).T
concept_summary["missing"] = valid_patients[concept_columns].isna().sum()
print("\n Medical concepts summary:")
print(concept_summary.to_string())
print("\nValues for each medical concept:")

for concept in concept_columns:
    print(f"\n{concept}")
    print(valid_patients[concept].value_counts(dropna=False))

# We create a new dataset with only the 9 medical concepts avaliable.
concepts_encoded = valid_patients[concept_columns].copy()

# As we have some missing values we will use the original methodology where the missing values were treated as 0 in a binary transformation.
binary_columns = [
    col for col in concept_columns
    if col != "Appendix_Wall_Layers"
]

for col in binary_columns:
    concepts_encoded[col] = concepts_encoded[col].map({
        "yes": 1,
        "no": 0
    })

# For Appendix Wall Layers we will use also binary classification assmunig only "intact" as a negative value. The rest possible classes will be treated as 1.
concepts_encoded["Appendix_Wall_Layers"] = (
    concepts_encoded["Appendix_Wall_Layers"].map({
        "intact": 0,
        "raised": 1,
        "partially raised": 1,
        "upset": 1,
        "no": 0
    })
)

# For the missing values we take 0 as their value as it was done in the original paper. By dping this we retain the missing values in concepts_ encoded and we have other version where missing values are turned zero (concepts_paper).
concepts_paper = concepts_encoded.fillna(0).astype(int)

print("\nEncoded medical concepts:")

for concept in concept_columns:
    print(f"\n{concept}")
    print(concepts_paper[concept].value_counts(dropna=False))


