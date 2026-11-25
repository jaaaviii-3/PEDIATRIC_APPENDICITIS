
# In the original methodology, CLAHE is applied when passing the training
# dataset to the neural network. This script is a common loader that can
# be used for both CNN and CBM after the 400 x 400 cropping.

from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt


# =============================================================================
# STEP 13.22 — SHARED IMAGE LOADER FOR CNN AND CBM
# =============================================================================

def load_model_image(image_path, return_preview=False):

    # 1. Load the cropped grayscale image.
    # We use np.fromfile and cv2.imdecode to handle accented Windows paths.
    image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    if image.shape != (400, 400):
        raise ValueError(f"Unexpected image shape: {image.shape}")

    # 2. Apply CLAHE using the original researchers' configuration.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(16, 16)
    )

    enhanced_image = clahe.apply(image)

    # 3. Normalize pixel intensities from [0, 255] to [0, 1].
    normalized_image = enhanced_image.astype(np.float32) / 255.0

    # 4. Convert the grayscale image into a three-channel PyTorch tensor.
    # Initial shape: (400, 400)
    image_tensor = torch.from_numpy(normalized_image).float()

    # Add channel dimension: (1, 400, 400)
    image_tensor = image_tensor.unsqueeze(0)

    # Replicate grayscale into three channels: (3, 400, 400)
    image_tensor = image_tensor.repeat(3, 1, 1)

    # 5. Apply ImageNet normalization for pretrained ResNet-18.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image_tensor = (image_tensor - mean) / std

    # 6. Return the final tensor and optionally the images for visualization.
    # During model training, we only need the tensor.
    # During testing, we also return the original and CLAHE-enhanced images.

    if return_preview:
        return image_tensor, image, enhanced_image

    return image_tensor


# =============================================================================
# TEST THE LOADER ON ONE IMAGE
# =============================================================================

if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    manifest_path = (
        project_dir / "data" / "processed" / "cropped_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    # Select the first successfully cropped image.
    sample = manifest[
        manifest["crop_status"] == "success"
    ].iloc[0]

    image_path = project_dir / sample["cropped_path"]

    # We use return_preview=True because we want the tensor
    # AND the two images for visualization.
    image_tensor, original, enhanced = load_model_image(
        image_path,
        return_preview=True
    )

    # Verify the preprocessing output.
    print("\n--- Final image preprocessing verification ---")
    print("Patient:", sample["patient_id"])
    print("Diagnosis:", sample["diagnosis"])
    print("Original shape:", original.shape)
    print("Enhanced shape:", enhanced.shape)
    print("Tensor shape:", image_tensor.shape)
    print("Tensor dtype:", image_tensor.dtype)
    print("Minimum tensor value:", image_tensor.min().item())
    print("Maximum tensor value:", image_tensor.max().item())
    print("All values finite:", torch.isfinite(image_tensor).all().item())

    # Verify that the output is compatible with ResNet-18.
    assert image_tensor.shape == (3, 400, 400)
    assert torch.isfinite(image_tensor).all()

    print("\nImage preprocessing completed successfully!")

    # Compare the original and CLAHE-enhanced ultrasound images.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Before CLAHE")

    axes[1].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("After CLAHE")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    # Display all figures at the very end.
    plt.show()
