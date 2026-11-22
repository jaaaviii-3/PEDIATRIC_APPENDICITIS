
from pathlib import Path
import pandas as pd
from PIL import Image
import cv2
import torch
import sys
import time
import matplotlib.pyplot as plt
from types import SimpleNamespace
from shutil import copy2


# =============================================================================
# STEP 13.1 — LOAD THE PREPARED DATASET
# =============================================================================

# We import the cleaned dataset from our manifest created before in the preparation script.
project_dir = Path(__file__).resolve().parent.parent
manifest_path = project_dir / "data" / "prepared" / "image_manifest.csv"
manifest = pd.read_csv(manifest_path)

# Check for missing images during the manifest upload.
missing_files = 0

for image_path in manifest["image_path"]:
    full_path = project_dir / image_path

    if not full_path.is_file():
        missing_files += 1

print("Images in manifest:", len(manifest))
print("Missing image files:", missing_files)

# We have now checked that every image is available from our manifest.


# =============================================================================
# STEP 13.2 — CHECK THE HARDWARE ENVIRONMENT
# =============================================================================

# We now check the availability of a GPU for preprocessing,
# as it was used in the original paper.

print("\n--- DeepFill environment check ---")
print("OpenCV version:", cv2.__version__)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
else:
    print("PyTorch cannot currently access an NVIDIA GPU.")

# We have no access to a CUDA-compatible GPU currently.
# Therefore, we will execute DeepFill using the CPU.


# =============================================================================
# STEP 13.3 — LOAD THE PRETRAINED DEEPFILL CHECKPOINT
# =============================================================================

# We load the DeepFill preprocessing model to eliminate the annotations
# contained in the ultrasound images.
#
# First, we load the weights learned during the original training process
# into a variable called checkpoint.

checkpoint_path = (
    project_dir
    / "appendicitis_paper_reference"
    / "DeepFill"
    / "pretrained_model"
    / "deepfillv2_WGAN_G_epoch40_batchsize4.pth"
)

print("\nDeepFill checkpoint exists:", checkpoint_path.is_file())

if not checkpoint_path.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("\n--- DeepFill checkpoint information ---")
print("Checkpoint type:", type(checkpoint))
print("Number of entries:", len(checkpoint))

print("\nFirst five checkpoint keys:")

for key in list(checkpoint.keys())[:5]:
    print(key)


# =============================================================================
# STEP 13.4 — CREATE THE ORIGINAL DEEPFILL ARCHITECTURE
# =============================================================================

# Once we know the parameter values, we can now load the architecture
# of DeepFill to perform the preprocessing.

reference_dir = checkpoint_path.parents[2]  # Repository where the model is saved.

sys.path.insert(0, str(reference_dir))

# We allow the script to import the DeepFill architecture from the
# original researchers' repository.

from DeepFill.network import GatedGenerator

# DeepFill uses a GatedGenerator neural network.
# We configure it with the same parameters used in the original paper.
#
# The model receives 4 input channels (RGB + annotation mask)
# and produces 3 output channels (RGB).
#
# "opt" contains the network configuration, not an optimizer.

opt = SimpleNamespace(
    in_channels=4,
    out_channels=3,
    latent_channels=48,
    pad_type="zero",
    activation="elu",
    norm="none"
)

model = GatedGenerator(opt)

print("\nDeepFill parameter architecture created.")
print("Model parameter entries:", len(model.state_dict()))

# We load the checkpoint weights into the model.
model.load_state_dict(checkpoint)

# We set the model to evaluation mode because it is already trained.
model.eval()

# The original contextual attention layer uses CUDA internally.
# We disable this behavior so that temporary tensors are created on the CPU.
model.context_attention.use_cuda = False

print("Pretrained weights loaded successfully.")
print("Model device:", next(model.parameters()).device)


# =============================================================================
# STEP 13.5 — PREPARE ONE ULTRASOUND IMAGE
# =============================================================================

# We now have the DeepFill architecture created.
#
# This model needs two inputs:
#   1. The ultrasound image.
#   2. A mask that tells the model which pixels should be reconstructed.
#
# The mask is a binary image (BW):
#   - White represents pixels to reconstruct.
#   - Black represents pixels to preserve.
#
# We will use the same color-based mask-generation procedure as the
# original paper authors.
#
# We first try on one image before preprocessing every image.

# IMPORTANT:
# OpenCV can have problems reading Windows paths with accented characters.
# For this reason, we use a temporary directory containing only ASCII characters.
#
# The original dataset remains unchanged.

test_dir = Path("C:/TRABAJO/deepfill_test")

input_dir = test_dir / "input"
image_dir = test_dir / "images"
mask_dir = test_dir / "masks"

for folder in [input_dir, image_dir, mask_dir]:
    folder.mkdir(parents=True, exist_ok=True)

# We select the first image from our manifest and copy it to the
# temporary folder instead of moving it.

first_path = project_dir / manifest.iloc[0]["image_path"]
copied_path = input_dir / first_path.name

copy2(first_path, copied_path)

print("\nSelected test image:", first_path.name)

# We verify that OpenCV can read the copied image.

test_image = cv2.imread(str(copied_path))

print("ASCII-only path:", str(copied_path).isascii())
print("OpenCV can read image:", test_image is not None)

if test_image is None:
    raise RuntimeError("OpenCV could not read the copied ultrasound image.")


# =============================================================================
# STEP 13.6 — GENERATE THE ANNOTATION MASK
# =============================================================================

# The original paper also uses annotation templates to detect certain
# graphical patterns.
#
# However, these templates are not present in our downloaded repository.
# Therefore, we create an empty template directory for testing.
#
# IMPORTANT:
# We are currently reproducing only the color-based annotation detection,
# not the complete original template-matching procedure.

template_dir = test_dir / "patterns"
template_dir.mkdir(parents=True, exist_ok=True)

print("Annotation templates available:", len(list(template_dir.iterdir())))

# We use the original researchers' preprocessing function to generate
# an annotation mask and prepare the ultrasound image for DeepFill.

from DeepFill.cv_utils import prepare_inpainting

prepare_inpainting(
    image_dir=str(input_dir),
    test_dir=str(image_dir),
    mask_dir=str(mask_dir),
    template_dir=str(template_dir)
)

print("\nPrepared images:", len(list(image_dir.iterdir())))
print("Generated masks:", len(list(mask_dir.iterdir())))


# =============================================================================
# STEP 13.7 — INSPECT THE ANNOTATION MASK
# =============================================================================

# We load the original image, the image prepared for DeepFill,
# and the binary annotation mask.

prepared_path = image_dir / (first_path.stem + ".png")
mask_path = mask_dir / (first_path.stem + ".png")

original = cv2.imread(str(copied_path))
prepared = cv2.imread(str(prepared_path))
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if original is None or prepared is None or mask is None:
    raise RuntimeError("One or more images could not be loaded.")

print("\n--- Annotation mask inspection ---")
print("Original shape:", original.shape)
print("Prepared shape:", prepared.shape)
print("Mask shape:", mask.shape)

# We calculate the proportion of pixels selected for reconstruction.

masked_pixels = cv2.countNonZero(mask)
total_pixels = mask.size

masked_percentage = 100 * masked_pixels / total_pixels

print("Masked pixels:", masked_pixels)
print("Total pixels:", total_pixels)
print(f"Masked area: {masked_percentage:.2f}%")


# =============================================================================
# STEP 13.8 — CONVERT THE IMAGE AND MASK INTO PYTORCH TENSORS
# =============================================================================

# OpenCV images have dimensions (Height, Width, Channels).
# PyTorch convolutional networks expect:
#
# (Batch, Channels, Height, Width)
#
# We convert the image from BGR to RGB and normalize its pixel values
# from [0, 255] to [0, 1].

rgb_image = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)

image_tensor = torch.from_numpy(
    rgb_image.astype("float32") / 255.0
)

# We move the channel dimension to the front and add a batch dimension.
image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)

# We also convert the binary mask into a PyTorch tensor.
# The mask requires only one channel.

mask_tensor = torch.from_numpy(
    mask.astype("float32") / 255.0
)

mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

print("\n--- DeepFill input verification ---")
print("Image tensor shape:", image_tensor.shape)
print("Mask tensor shape:", mask_tensor.shape)
print("Image range:", image_tensor.min().item(), image_tensor.max().item())
print("Mask unique values:", torch.unique(mask_tensor))


# =============================================================================
# STEP 13.9 — RUN DEEPFILL AT THE ORIGINAL PREPROCESSING RESOLUTION
# =============================================================================

# We previously tested DeepFill at different resolutions:
#
# 96 x 128:   less than 1 second
# 256 x 336:  approximately 1.28 seconds
# 384 x 512:  approximately 3.90 seconds
# 512 x 680:  approximately 10.90 seconds
#
# We have confirmed that full-resolution inference is possible on our CPU.
#
# Therefore, we now use the original DeepFill input resolution.
# The dimensions are specified as (Height, Width).

test_size = (512, 680)

# Resize the prepared image using bilinear interpolation.
# Resize the mask using nearest-neighbor interpolation to preserve binary values.

small_image = torch.nn.functional.interpolate(
    image_tensor,
    size=test_size,
    mode="bilinear",
    align_corners=False
)

small_mask = torch.nn.functional.interpolate(
    mask_tensor,
    size=test_size,
    mode="nearest"
)

print("\n--- DeepFill input dimensions ---")
print("Image:", small_image.shape)
print("Mask:", small_mask.shape)

# We execute the pretrained neural network without calculating gradients
# because we are performing inference, not training.

print("\nRunning DeepFill inference on CPU...")

start_time = time.perf_counter()

with torch.inference_mode():
    coarse_output, refined_output = model(small_image, small_mask)

elapsed_time = time.perf_counter() - start_time

print("DeepFill inference completed.")
print(f"Inference time: {elapsed_time:.2f} seconds")

print("\n--- DeepFill output verification ---")
print("Coarse output:", coarse_output.shape)
print("Refined output:", refined_output.shape)

print(
    "Refined values finite:",
    torch.isfinite(refined_output).all().item()
)


# =============================================================================
# STEP 13.10 — CONSTRUCT THE FINAL INPAINTED IMAGE
# =============================================================================

# DeepFill returns two reconstructions:
#
#   coarse_output:  initial reconstruction.
#   refined_output: final reconstruction.
#
# However, we do not want to replace the entire ultrasound image with
# the neural network output.
#
# We only want to modify the pixels identified by the annotation mask.
#
# Therefore, we combine the original image with the reconstructed regions:
#
# Final image = Original * (1 - Mask) + DeepFill prediction * Mask
#
# When Mask = 0, the original pixel is preserved.
# When Mask = 1, the DeepFill reconstruction is used.

inpainted_image = (
    small_image * (1 - small_mask)
    + refined_output * small_mask
)

print("\n--- Inpainting verification ---")
print("Reconstructed image shape:", inpainted_image.shape)

print(
    "Reconstructed values:",
    inpainted_image.min().item(),
    inpainted_image.max().item()
)

# We verify that the original image is unchanged outside the mask.

unchanged_pixels = torch.allclose(
    inpainted_image * (1 - small_mask),
    small_image * (1 - small_mask)
)

print("Unmasked pixels preserved:", unchanged_pixels)


# =============================================================================
# STEP 13.11 — CONVERT THE RECONSTRUCTED IMAGE FOR VISUALIZATION
# =============================================================================

# PyTorch stores the reconstructed image as (1, 3, 512, 680).
# Matplotlib expects an image with shape (512, 680, 3).
#
# We remove the batch dimension, move the channels to the end,
# and clamp the pixel values to [0, 1] for visualization.

result_display = (
    inpainted_image
    .squeeze(0)
    .permute(1, 2, 0)
    .clamp(0, 1)
    .cpu()
    .numpy()
)

output_dir = test_dir / "results"
output_dir.mkdir(parents = True, exist_ok = True)
result_unit8 = (result_display*255).round().astype("uint8")
result_bgr = cv2.cvtColor(result_unit8, cv2.COLOR_RGB2BGR)
output_path = output_dir / (first_path.stem + "_deepfilled.png")
saved = cv2.imwrite(str(output_path), result_bgr)
print("\n--- DeepFill output saved ---")
print("Image saved successfully:", saved)
print("Output path:", output_path)

# =============================================================================
# STEP 13.12 — COMPARE BEFORE AND AFTER DEEPFILL
# =============================================================================

# We visualize:
#   1. The prepared ultrasound image before DeepFill.
#   2. The annotation mask identifying regions to reconstruct.
#   3. The reconstructed ultrasound image after DeepFill.
#
# All calculations and terminal outputs are completed before displaying plots.

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].imshow(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB))
axes[0].set_title("Before DeepFill")

axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Annotation mask")

axes[2].imshow(result_display)
axes[2].set_title("After DeepFill")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# We use only one plt.show() at the end of the script.
plt.show()
