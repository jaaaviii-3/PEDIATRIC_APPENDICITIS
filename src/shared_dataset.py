
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Import the image preprocessing function developed previously.
# This works whether the file is run directly or imported from src.
if __package__:
    from .image_loader import load_model_image
else:
    from image_loader import load_model_image


# =============================================================================
# STEP 13.26 — SHARED DATASET FOR CNN AND CBM
# =============================================================================

# These are the nine clinical ultrasound concepts selected for the CBM.
# Their order must remain identical during training and evaluation.

CONCEPT_COLUMNS = [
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

# Diagnosis encoding:
# 0 = no appendicitis
# 1 = appendicitis

DIAGNOSIS_MAPPING = {
    "no appendicitis": 0,
    "appendicitis": 1
}


class AppendicitisDataset(Dataset):

    def __init__(self, split, return_observed_mask=False):

        # Locate the project folder.
        self.project_dir = Path(__file__).resolve().parent.parent

        # Load the shared manifest containing images, diagnoses and concepts.
        manifest_path = (
            self.project_dir
            / "data"
            / "processed"
            / "model_manifest_with_concepts.csv"
        )

        manifest = pd.read_csv(manifest_path)

        # Select only the requested partition.
        if split not in ["train", "val", "test"]:
            raise ValueError(f"Unknown dataset split: {split}")

        self.data = (
            manifest[manifest["split"] == split]
            .reset_index(drop=True)
            .copy()
        )

        if self.data.empty:
            raise RuntimeError(f"No images found for split: {split}")

        # Validate the diagnosis labels.
        if not self.data["diagnosis"].isin(DIAGNOSIS_MAPPING).all():
            raise ValueError("Unexpected diagnosis label found.")

        # Validate the binary concept labels.
        for concept in CONCEPT_COLUMNS:
            if not self.data[concept].isin([0, 1]).all():
                raise ValueError(f"Invalid values in concept: {concept}")

        # Optional observation mask for concept training.
        # 1 = concept originally observed
        # 0 = concept originally missing
        self.return_observed_mask = return_observed_mask

        print(
            f"Loaded {split}: "
            f"{len(self.data)} images, "
            f"{self.data['patient_id'].nunique()} patients"
        )

    def __len__(self):

        # Return the number of images in the selected partition.
        return len(self.data)

    def __getitem__(self, index):

        # Select one image record.
        row = self.data.iloc[index]

        # ---------------------------------------------------------------------
        # 1. Load and preprocess the ultrasound image.
        # ---------------------------------------------------------------------

        image_path = self.project_dir / row["cropped_path"]

        # This applies CLAHE, intensity scaling and ImageNet normalization.
        image = load_model_image(image_path)

        # ---------------------------------------------------------------------
        # 2. Encode the diagnosis.
        # ---------------------------------------------------------------------

        diagnosis = torch.tensor(
            DIAGNOSIS_MAPPING[row["diagnosis"]],
            dtype=torch.long
        )

        # ---------------------------------------------------------------------
        # 3. Load the nine clinical concepts.
        # ---------------------------------------------------------------------

        concepts = torch.from_numpy(
            row[CONCEPT_COLUMNS].to_numpy(dtype=np.float32)
        )

        # ---------------------------------------------------------------------
        # 4. Preserve the patient identifier.
        # ---------------------------------------------------------------------

        patient_id = torch.tensor(
            int(row["patient_id"]),
            dtype=torch.long
        )

        # ---------------------------------------------------------------------
        # 5. Return the requested information.
        # ---------------------------------------------------------------------

        if self.return_observed_mask:

            observed_columns = [
                f"{concept}_observed"
                for concept in CONCEPT_COLUMNS
            ]

            observed_mask = torch.from_numpy(
                row[observed_columns].to_numpy(dtype=np.float32)
            )

            return image, diagnosis, concepts, patient_id, observed_mask

        return image, diagnosis, concepts, patient_id


# =============================================================================
# TEST THE SHARED DATASET
# =============================================================================

if __name__ == "__main__":

    # Create the three partitions.
    train_dataset = AppendicitisDataset(split="train")
    val_dataset = AppendicitisDataset(split="val")
    test_dataset = AppendicitisDataset(split="test")

    # Verify their sizes.
    assert len(train_dataset) == 1281
    assert len(val_dataset) == 232
    assert len(test_dataset) == 192

    # Load one image and its corresponding labels.
    image, diagnosis, concepts, patient_id = train_dataset[0]

    print("\n--- Single-image verification ---")
    print("Image shape:", image.shape)
    print("Diagnosis:", diagnosis.item())
    print("Concept shape:", concepts.shape)
    print("Concept values:", concepts.tolist())
    print("Patient ID:", patient_id.item())

    assert image.shape == (3, 400, 400)
    assert concepts.shape == (9,)
    assert torch.isfinite(image).all()

    # -------------------------------------------------------------------------
    # Create a DataLoader.
    # -------------------------------------------------------------------------

    # DataLoader groups individual images into batches for neural networks.
    # We start with a small batch because we are working on a CPU.

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )

    # Retrieve one batch.
    batch_images, batch_diagnoses, batch_concepts, batch_patients = next(
        iter(train_loader)
    )

    print("\n--- DataLoader verification ---")
    print("Batch images:", batch_images.shape)
    print("Batch diagnoses:", batch_diagnoses.shape)
    print("Batch concepts:", batch_concepts.shape)
    print("Batch patient IDs:", batch_patients.shape)

    assert batch_images.shape == (2, 3, 400, 400)
    assert batch_diagnoses.shape == (2,)
    assert batch_concepts.shape == (2, 9)

    # -------------------------------------------------------------------------
    # Verify optional observation masks for the CBM.
    # -------------------------------------------------------------------------

    cbm_dataset = AppendicitisDataset(
        split="train",
        return_observed_mask=True
    )

    image, diagnosis, concepts, patient_id, observed = cbm_dataset[0]

    print("\n--- Clinical observation verification ---")
    print("Concept values:", concepts.tolist())
    print("Originally observed:", observed.tolist())

    assert observed.shape == (9,)
    assert torch.isfinite(observed).all()

    print("\nShared dataset verification completed successfully!")
