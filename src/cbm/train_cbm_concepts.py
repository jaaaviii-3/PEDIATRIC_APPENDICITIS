# First stage of the CBM: predict the 9 clinical concepts from each ultrasound image.
# The architecture is defined in cbm_model.py.
from pathlib import Path
import csv
import time
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms
from src.cbm.cbm_model import ConceptPredictor
from src.common.shared_dataset import AppendicitisDataset, CONCEPT_COLUMNS

torch.manual_seed(42)
device = torch.device("cpu")
BATCH_SIZE = 4
LEARNING_RATE = 0.0001
TOTAL_EPOCHS = 15
EPOCHS_PER_RUN = 15    # Use a smaller value to split the training: each run continues from the last checkpoint.
AUGMENT = False        # True repeats the data augmentation experiment, which did not improve validation.

project_dir = Path(__file__).resolve().parents[2]
run_name = "weighted_augmented" if AUGMENT else "weighted_auroc"
model_dir = project_dir / "models" / "cbm" / run_name
results_dir = project_dir / "results" / "cbm" / run_name
model_dir.mkdir(parents = True, exist_ok = True)
results_dir.mkdir(parents = True, exist_ok = True)
checkpoint_path = model_dir / "concept_latest.pth"
best_model_path = model_dir / "concept_best_path.pth"
best_macro_path = model_dir / "concept_best_macrof1.pth"
best_auroc_path = model_dir / "concept_best_auroc.pth"
history_path = results_dir / "concept_training_history.csv"

train_dataset = AppendicitisDataset(split = "train")
val_dataset = AppendicitisDataset(split = "val")
shuffle_generator = torch.Generator()
train_loader = DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle = True, num_workers = 0, generator = shuffle_generator)
val_loader = DataLoader(val_dataset, batch_size = BATCH_SIZE, shuffle = False, num_workers = 0)

# Random changes applied to TRAINING images only, when AUGMENT is True.
image_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
image_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
random_changes = transforms.Compose([
    transforms.RandomAffine(degrees = 10, translate = (0.05, 0.05), scale = (0.9, 1.1)),
    transforms.ColorJitter(brightness = 0.2, contrast = 0.2),
    transforms.RandomErasing(p = 0.5, scale = (0.02, 0.08), value = 0)
])

def augment(image):
    # Undo the ImageNet normalization to work with intensities between 0 and 1.
    image = (image * image_std + image_mean).clamp(0, 1)
    image = random_changes(image)
    # Add the same light noise to the three identical channels.
    image = (image + 0.02 * torch.randn(1, 400, 400)).clamp(0, 1)
    return (image - image_mean) / image_std

model = ConceptPredictor().to(device)
# Calculate class weights using TRAINING images only.
# Never calculate these weights using validation or test data.

positive_counts = torch.tensor(
    train_dataset.data[CONCEPT_COLUMNS].sum().to_numpy(),
    dtype=torch.float32
)

negative_counts = len(train_dataset) - positive_counts

# Give more importance to positive examples of rare concepts.
# Cap large weights at 10 to avoid excessively large penalties.
positive_weights = (
    negative_counts / positive_counts.clamp_min(1)
).clamp(max=10.0)

positive_weights = positive_weights.to(device)

# Weighted Binary Cross-Entropy.
criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
print("\n--- Concept class weights ---")
for concept, weight in zip(CONCEPT_COLUMNS, positive_weights):
    print(f"{concept}: {weight.item():.3f}")
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)
start_epoch = 0
best_val_loss = float("inf")
best_macro_f1 = float("-inf")
best_macro_auroc = float("-inf")
if checkpoint_path.is_file():
    checkpoint = torch.load(checkpoint_path, map_location = device, weights_only = True)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    best_val_loss = checkpoint["best_val_loss"]
    best_macro_f1 = checkpoint.get("best_macro_f1", float("-inf"))
    best_macro_auroc = checkpoint.get("best_macro_auroc", float("-inf"))
    print("\nPrevious training checkpoint found.")
    print("Completed epochs:", start_epoch)
else:
    print("\nNo previous training checkpoint found.")
    print("Starting concept predictor training from epoch 1.")
print("\n--- Training configuration ---")
print("Total planned epochs:", TOTAL_EPOCHS)
print("Epochs in this execution:", EPOCHS_PER_RUN)

end_epoch = min(TOTAL_EPOCHS, EPOCHS_PER_RUN + start_epoch)

for epoch in range(start_epoch, end_epoch):
    epoch_start = time.perf_counter()
    print(f"\n========== EPOCH {epoch + 1}/{TOTAL_EPOCHS} ==========")
    model.train()
    shuffle_generator.manual_seed(42 + epoch)
    train_loss_sum = 0.0
    for batch_index, (images, diagnoses, concepts, patient_ids) in enumerate(train_loader, start = 1):
        if AUGMENT:
            images = torch.stack([augment(image) for image in images])
        images = images.to(device)
        concepts = concepts.to(device)
        optimizer.zero_grad()
        concept_logits = model(images)
        loss = criterion(concept_logits, concepts)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss detected")
        loss.backward()
        optimizer.step()
        train_loss_sum += loss.item()*images.size(0)
        if batch_index % 50 == 0:
            print(
                f"Training batch {batch_index}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )
    train_loss = train_loss_sum / len(train_dataset)

    model.eval()
    val_loss_sum = 0.0
    tp = torch.zeros(9, dtype=torch.long)
    fp = torch.zeros(9, dtype=torch.long)
    fn = torch.zeros(9, dtype=torch.long)
    val_probabilities, val_concepts, val_patients = [], [], []
    with torch.inference_mode():
        for images, diagnoses, concepts, patient_ids in val_loader:
            images = images.to(device)
            concepts = concepts.to(device)
            concept_logits = model(images)
            loss = criterion(concept_logits, concepts)
            val_loss_sum += loss.item()*images.size(0)
            probabilities = torch.sigmoid(concept_logits)
            val_probabilities.append(probabilities.cpu())
            val_concepts.append(concepts.cpu())
            val_patients.extend(patient_ids.tolist())
            predicted = probabilities >= 0.5
            actual = concepts == 1
            tp += (predicted & actual).sum(dim=0).cpu()
            fp += (predicted & ~actual).sum(dim=0).cpu()
            fn += (~predicted & actual).sum(dim=0).cpu()
        val_loss = val_loss_sum / len(val_dataset)
        print("\n--- Validation metrics per concept ---")
        concept_f1_scores = []
        for i, concept in enumerate(CONCEPT_COLUMNS):

            precision = tp[i].item() / max(
                tp[i].item() + fp[i].item(), 1
            )

            recall = tp[i].item() / max(
                tp[i].item() + fn[i].item(), 1
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0 else 0.0
            )
            concept_f1_scores.append(f1)
            print(
                f"{concept}: "
                f"Precision={precision:.3f} | "
                f"Recall={recall:.3f} | "
                f"F1={f1:.3f} | "
                f"Predicted positives={int(tp[i] + fp[i])} | "
                f"Actual positives={int(tp[i] + fn[i])}"
            )
        macro_f1 = sum(concept_f1_scores) / len(concept_f1_scores)
        print(f"\n Validation Macro-F1: {macro_f1:.4f}")
        # Patient level: average the probabilities of all images of a patient.
        patient_probs = pd.DataFrame(torch.cat(val_probabilities).numpy()).groupby(pd.Series(val_patients)).mean()
        patient_labels = pd.DataFrame(torch.cat(val_concepts).numpy()).groupby(pd.Series(val_patients)).first()
        aurocs = []
        print("\n--- Validation AUROC per concept (patient level) ---")
        for i, concept in enumerate(CONCEPT_COLUMNS):
            auroc = float(roc_auc_score(patient_labels[i], patient_probs[i]))
            aurocs.append(auroc)
            print(f"{concept}: AUROC={auroc:.3f}")
        macro_auroc = sum(aurocs) / len(aurocs)
        print(f"Validation Macro-AUROC: {macro_auroc:.4f}")
        if macro_auroc > best_macro_auroc:
            best_macro_auroc = macro_auroc
            torch.save({"epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "best_macro_auroc": best_macro_auroc,
                        "val_loss": val_loss},
                        best_auroc_path)
        is_best_macro = macro_f1 > best_macro_f1
        if is_best_macro:
            best_macro_f1 = macro_f1
            torch.save({"epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "best_macro_f1": best_macro_f1,
                        "val_loss": val_loss},
                        best_macro_path)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "best_val_loss": best_val_loss},
                best_model_path)
        torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "best_macro_f1": best_macro_f1,
            "best_macro_auroc": best_macro_auroc},
        checkpoint_path)
    epoch_time = time.perf_counter() - epoch_start
    history_row = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "epoch_time_sec": epoch_time,
        "macro_f1": macro_f1,
        "macro_auroc": macro_auroc}

    with open(history_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history_row.keys()))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(history_row)
    print(f"\n--- Epoch {epoch + 1} results ---")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Epoch duration: {epoch_time:.1f} seconds")
    print("Best model updated:", is_best)
    print("Checkpoint saved successfully.")


print("\n--- Training execution finished ---")
print("Completed epochs:", end_epoch)
print("Latest checkpoint:", checkpoint_path)
print("Best model:", best_model_path)
print("Best Macro-F1 model:", best_macro_path)
print("Training history:", history_path)

