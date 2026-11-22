from pathlib import Path
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent.parent
manifest = pd.read_csv(project_dir / "data" / "prepared" / "image_manifest.csv")

# In this script we select 4 random images (2 positive 2 negatives) to perform DeepFill on their images to check how does it work before going on the full dataset.
train_mainfest = manifest[manifest["split"] == "train"]
unique_patients = train_mainfest.drop_duplicates(subset = "patient_id")
test_samples = (unique_patients.groupby("diagnosis", group_keys = False).sample(n = 2, random_state = 42))
selection_path = (project_dir / "data" / "prepared" / "deepfill_review_samples.csv")
test_samples.to_csv(selection_path, index = False)
print("\n Selection saved:", selection_path)
print("\n--- DeepFill review patients ---")
print(test_samples[["patient_id", "diagnosis", "split", "image_path"]])
assert (test_samples["split"] == "train").all()
fig, axes = plt.subplots(1, 4, figsize = (16, 5))
for ax, (_, row) in zip(axes, test_samples.iterrows()):
    image_path = project_dir / row["image_path"]
    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))
        ax.set_title(f"Patient {row['patient_id']}\n{row['diagnosis']}")
    ax.axis("off")
plt.tight_layout()
plt.show()