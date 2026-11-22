# We are going to run DeepFill through the same 4 images we saved in select_test_images.py in the las .csv we created.
from pathlib import Path
from shutil import copy2
import pandas as pd
import sys

project_dir = Path(__file__).resolve(). parent.parent
selection_path = (project_dir / "data" / "prepared" / "deepfill_review_samples.csv")
samples = pd.read_csv(selection_path)
print("Selected images:", len(samples))
print("Patient IDs:", samples["patient_id"].tolist())
assert(samples["split"] == "train").all()

# We create temporary directories to save the images
test_dir = Path("C:/TRABAJO/deepfill_review")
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