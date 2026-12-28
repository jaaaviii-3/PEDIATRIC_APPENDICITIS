from pathlib import Path
import pandas as pd
from zipfile import ZipFile

project_dir = Path(__file__).resolve().parents[2]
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
# We check first for class imbalance 
print("\n Diagnosis distribution:")
print(df["Diagnosis"].value_counts(dropna=False))

# There is more records with positive diagnosis than negative so we have some class imbalance.
#We now check how much images are per patient to see how we can link them for our CNN not to present data leakage.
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
# The original study used 579 patients instead of the available 760 and  1709 ultrasound images so we need to check how many images those 579 matching label have refered to to see if this was the reason why they used 579 instead of 760 images.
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

# We create a new dataset with only the 9 medical concepts available.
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

# Once we have the medical concepts encoded we will now step into the phase of analyzing the images (dimensions, input channels, annotations, preprocessing...).

from PIL import Image
from collections import Counter

with Image.open(valid_images[0]) as img:
    print("\n First image:", valid_images[0].name)
    print("Dimensions:", img.size)
    print("Color mode:", img.mode)
    print("Format:", img.format)

image_sizes = Counter()
image_modes = Counter()
for path in valid_images:
    with Image.open(path) as img:
        image_sizes[img.size] += 1
        image_modes[img.mode] += 1
print("\n Different image sizes:", len(image_sizes))
print("\n Most common image dimensions:")
for size, count in image_sizes.most_common(10):
    print(size, ":", count, "images")
print("\n Image color modes:")
print(image_modes)

# We have different image dimensions so we will need to do some type of resizing as all of them dont have the same aspect ratio.
# Most of the images have RGB coding but 11 of them also have some transparency measure (RGBA).
# We can display some images so that we see their actual format and appearence.
import matplotlib.pyplot as plt

diagnosis_by_id = valid_patients.set_index("US_Number")["Diagnosis"].to_dict()
selected_images = []
seen_patients = set()
for diagnosis in ["appendicitis", "no appendicitis"]:
    count = 0
    for image in valid_images:
        patient_id = int(image.name.split(".")[0])
        if patient_id in seen_patients:
            continue
        if diagnosis_by_id.get(patient_id) == diagnosis:
            selected_images.append((image, patient_id, diagnosis))
            seen_patients.add(patient_id)
            count += 1
        if count == 3:
            break

fig, axes = plt.subplots(2, 3, figsize = (12, 7))
for ax, (path, patient_id, diagnosis) in zip(axes.flat, selected_images):
    with Image.open(path) as img:
        ax.imshow(img.convert("RGB"))
    ax.set_title(f"Patients {patient_id} \n {diagnosis}")
    ax.axis("off")
plt.tight_layout()

# For resizing we will use black padding instead of cutting images into smaller ones.
from PIL import ImageOps
image_path = valid_images[0]
with Image.open(image_path) as img:
    original = img.convert("RGB")
# We use 224x224 resizing as it is a common size for ResNet 18 CNN architecture.
resized = ImageOps.pad(original, (224, 224), method = Image.Resampling.BILINEAR, color = (0, 0, 0))
fig2, axes2 = plt.subplots(1, 2, figsize = (10, 5))
axes2[0].imshow(original)
axes2[0].set_title("Original Image")
axes2[1].imshow(resized)
axes2[1].set_title("Resized Image")
for ax in axes2:
    ax.axis("off")
plt.tight_layout()
plt.show()

# Conclusion: resizing to 224x224 makes us lose a lot of information about the images so we need to change the methodology. We will replicate the original paper's methodology in other script.
# We have seen we have 578 useful patients that have matching IDs and diagnosis and 1721 images that can be used. 
# We have encoded the 9 medical concepts used for our CBM following the original paper methodology.
# We now need to go back to the papers dataset sizes (579 patients and 1709 images) and make the appropriate preprocessing.