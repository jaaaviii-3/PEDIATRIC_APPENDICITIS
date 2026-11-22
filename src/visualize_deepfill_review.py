
from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt

# =============================================================================
# STEP 13.19 — VISUAL COMPARISON OF MULTIPLE DEEPFILL RESULTS
# =============================================================================

# We load the same four training images selected for our DeepFill review.
# We do not need to execute DeepFill again because the reconstructed
# images have already been saved.

project_dir = Path(__file__).resolve().parent.parent

selection_path = (
    project_dir / "data" / "prepared" / "deepfill_review_samples.csv"
)

samples = pd.read_csv(selection_path)

# Locate the prepared images, masks and reconstructed results.
test_dir = Path("C:/TRABAJO/deepfill_review")

image_dir = test_dir / "images"
mask_dir = test_dir / "masks"
results_dir = test_dir / "results"

assert (samples["split"] == "train").all()

# Create a figure with one row per patient and three columns:
# 1. Image before DeepFill.
# 2. Annotation mask.
# 3. Image after DeepFill.

fig, axes = plt.subplots(
    nrows=len(samples),
    ncols=3,
    figsize=(15, 13)
)

column_titles = [
    "Before DeepFill",
    "Annotation mask",
    "After DeepFill"
]

for col, title in enumerate(column_titles):
    axes[0, col].set_title(title, fontsize=13, fontweight="bold")

# We iterate through the four patients and display their results.
for i, (_, row) in enumerate(samples.iterrows()):

    patient_id = row["patient_id"]
    diagnosis = row["diagnosis"]

    original_name = Path(row["image_path"]).name
    image_stem = Path(original_name).stem

    prepared_path = image_dir / (image_stem + ".png")
    mask_path = mask_dir / (image_stem + ".png")
    result_path = results_dir / (image_stem + "_deepfilled.png")

    # Load the three images using OpenCV.
    before = cv2.imread(str(prepared_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    after = cv2.imread(str(result_path))

    if before is None or mask is None or after is None:
        raise RuntimeError(
            f"Missing comparison image for patient {patient_id}"
        )

    # Convert OpenCV images from BGR to RGB for Matplotlib.
    before_rgb = cv2.cvtColor(before, cv2.COLOR_BGR2RGB)
    after_rgb = cv2.cvtColor(after, cv2.COLOR_BGR2RGB)

    # Calculate the percentage of pixels selected by the mask.
    masked_percentage = 100 * cv2.countNonZero(mask) / mask.size

    print(
        f"Patient {patient_id} | {diagnosis} | "
        f"Masked area: {masked_percentage:.2f}%"
    )

    # Display all three images in the corresponding patient row.
    axes[i, 0].imshow(before_rgb)
    axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[i, 2].imshow(after_rgb)

    # Identify the patient on the left side of the figure.
    axes[i, 0].set_ylabel(
        f"Patient {patient_id}\n{diagnosis}",
        fontsize=11,
        rotation=90,
        labelpad=15
    )

    for ax in axes[i]:
        ax.set_xticks([])
        ax.set_yticks([])

# Adjust the layout and save the comparison figure.
fig.suptitle(
    "DeepFill Annotation Removal — Four-Patient Review",
    fontsize=16,
    fontweight="bold",
    y=0.99
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

comparison_path = results_dir / "deepfill_comparison.png"

fig.savefig(comparison_path, dpi=180, bbox_inches="tight")

print("\n--- Visual review summary ---")
print("Patients compared:", len(samples))
print("Comparison figure saved:", comparison_path)

# Display all results only after computations and file saving.
plt.show()
