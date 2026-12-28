# Second stage of the CBM: predict the diagnosis from the 9 predicted concepts.
# The concept predictor is already trained and stays frozen. Only the small DiagnosisPredictor learns here.
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from src.cbm.cbm_model import ConceptPredictor, DiagnosisPredictor
from src.common.shared_dataset import AppendicitisDataset

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001
TOTAL_EPOCHS = 200

project_dir = Path(__file__).resolve().parents[2]
concept_model_path = project_dir / "models" / "cbm" / "weighted_auroc" / "concept_best_auroc.pth"
model_dir = project_dir / "models" / "cbm" / "diagnosis"
results_dir = project_dir / "results" / "cbm" / "diagnosis"
model_dir.mkdir(parents = True, exist_ok = True)
results_dir.mkdir(parents = True, exist_ok = True)
best_model_path = model_dir / "diagnosis_best.pth"
history_path = results_dir / "diagnosis_training_history.csv"

# STEP 1: LOAD THE TRAINED CONCEPT PREDICTOR
concept_checkpoint = torch.load(concept_model_path, map_location = "cpu", weights_only = True)
concept_model = ConceptPredictor()
concept_model.load_state_dict(concept_checkpoint["model_state_dict"])
concept_model.eval()
print("Concept model from epoch:", concept_checkpoint["epoch"])

# STEP 2: PREDICT THE 9 CONCEPTS OF EVERY IMAGE, ONLY ONCE
def predict_concepts(split):
    dataset = AppendicitisDataset(split = split)
    loader = DataLoader(dataset, batch_size = 4, shuffle = False, num_workers = 0)
    all_probabilities, all_diagnoses, all_patients = [], [], []
    with torch.inference_mode():
        for batch_index, (images, diagnoses, concepts, patient_ids) in enumerate(loader, start = 1):
            all_probabilities.append(torch.sigmoid(concept_model(images)))
            all_diagnoses.append(diagnoses.float())
            all_patients.extend(patient_ids.tolist())
            if batch_index % 50 == 0:
                print(f"Batch {batch_index}/{len(loader)}")
    # clone() gives normal tensors that can be used for training.
    return torch.cat(all_probabilities).clone(), torch.cat(all_diagnoses).clone(), all_patients

print("\n--- Predicting concepts ---")
train_concepts, train_diagnoses, train_patients = predict_concepts("train")
val_concepts, val_diagnoses, val_patients = predict_concepts("val")

# STEP 3: TRAIN THE DIAGNOSIS PREDICTOR
torch.manual_seed(SEED)
model = DiagnosisPredictor()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)
train_loader = DataLoader(TensorDataset(train_concepts, train_diagnoses), batch_size = BATCH_SIZE, shuffle = True)

# Patient level: average the probabilities of all images of a patient, as in the CNN.
def patient_auroc(probabilities, diagnoses, patients):
    table = pd.DataFrame({"patient_id": patients, "diagnosis": diagnoses.numpy(), "probability": probabilities.numpy()})
    table = table.groupby("patient_id").agg({"diagnosis": "first", "probability": "mean"})
    return float(roc_auc_score(table["diagnosis"], table["probability"]))

history = []
best_val_auroc = float("-inf")
best_epoch = 0
print("\n--- Training the diagnosis predictor ---")
for epoch in range(1, TOTAL_EPOCHS + 1):
    model.train()
    for concepts, diagnoses in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(concepts), diagnoses)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        train_logits = model(train_concepts)
        val_logits = model(val_concepts)
    train_loss = criterion(train_logits, train_diagnoses).item()
    val_loss = criterion(val_logits, val_diagnoses).item()
    train_auroc = patient_auroc(torch.sigmoid(train_logits), train_diagnoses, train_patients)
    val_auroc = patient_auroc(torch.sigmoid(val_logits), val_diagnoses, val_patients)
    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                    "train_auroc": train_auroc, "val_auroc": val_auroc})

    if val_auroc > best_val_auroc:
        best_val_auroc = val_auroc
        best_epoch = epoch
        torch.save({"epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auroc": val_auroc,
                    "val_loss": val_loss},
                    best_model_path)
    if epoch == 1 or epoch % 20 == 0:
        print(f"Epoch {epoch:3d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
              f"train AUROC {train_auroc:.3f} | val AUROC {val_auroc:.3f}")

pd.DataFrame(history).to_csv(history_path, index = False)
print("\n--- Training finished ---")
print(f"Best epoch: {best_epoch} (validation AUROC {best_val_auroc:.3f})")
print("Best model:", best_model_path)
print("Training history:", history_path)
