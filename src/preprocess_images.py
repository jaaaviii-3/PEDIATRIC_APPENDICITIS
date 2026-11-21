from pathlib import Path
import pandas as pd
from PIL import Image
import cv2
import torch

# We import the cleaned dataset from our manifest created before in the preparation script
project_dir = Path(__file__).resolve().parent.parent
manifest_path = project_dir / "data" / "prepared" / "image_manifest.csv"
manifest = pd.read_csv(manifest_path)

#Check for missing images
missing_files = 0
for image_path in manifest["image_path"]:
    full_path = project_dir / image_path
    if not full_path.is_file():
        missing_files += 1
print("Images in manifest:", len(manifest))
print("Missing image files:", missing_files)
# We have now checked that every image is avaliable from our manifest

# We now check the avaliability of a GPU for preprocessing as it was used in original paper.
print("\n--- DeepFill environment check ---")
print("OpenCV version:", cv2.__version__)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
else:
    print("PyTorch cannot currently access an NVIDIA GPU.")
