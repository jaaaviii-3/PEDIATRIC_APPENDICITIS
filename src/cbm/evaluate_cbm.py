# Final evaluation of the complete CBM: image -> 9 concepts -> diagnosis.
#   python -m src.cbm.evaluate_cbm           checks everything on VALIDATION (the test set is not opened)
#   python -m src.cbm.evaluate_cbm --test    final result on the TEST set. Run it once, when nothing else will change.
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from src.cbm.cbm_model import ConceptPredictor, DiagnosisPredictor
from src.common.shared_dataset import AppendicitisDataset, CONCEPT_COLUMNS

parser = argparse.ArgumentParser()
parser.add_argument("--test", action = "store_true", help = "evaluate on the held-out test set")
split = "test" if parser.parse_args().test else "val"

TARGET_SENSITIVITY = 0.90    # Same rule as evaluate_cnn.py
BOOTSTRAP_SAMPLES = 2000
INTERVENTION_ORDERS = 50
CBM_COLOR, CNN_COLOR = "#257de0", "#f47230"

project_dir = Path(__file__).resolve().parents[2]
concept_model_path = project_dir / "models" / "cbm" / "weighted_auroc" / "concept_best_auroc.pth"
diagnosis_model_path = project_dir / "models" / "cbm" / "diagnosis" / "diagnosis_best.pth"
cnn_predictions_path = project_dir / "results" / "cnn_patient_predictions.csv"
results_dir = project_dir / "results" / "cbm" / ("test" if split == "test" else "validation_check")
results_dir.mkdir(parents = True, exist_ok = True)

# STEP 1: LOAD BOTH TRAINED MODELS
concept_checkpoint = torch.load(concept_model_path, map_location = "cpu", weights_only = True)
concept_model = ConceptPredictor()
concept_model.load_state_dict(concept_checkpoint["model_state_dict"])
concept_model.eval()
diagnosis_checkpoint = torch.load(diagnosis_model_path, map_location = "cpu", weights_only = True)
diagnosis_model = DiagnosisPredictor()
diagnosis_model.load_state_dict(diagnosis_checkpoint["model_state_dict"])
diagnosis_model.eval()
print(f"Concept model: epoch {concept_checkpoint['epoch']} | Diagnosis model: epoch {diagnosis_checkpoint['epoch']}")

# STEP 2: PREDICTIONS
def diagnose(concepts):
    with torch.no_grad():
        return torch.sigmoid(diagnosis_model(torch.tensor(concepts, dtype = torch.float32))).numpy()

def predict_images(split_name):
    dataset = AppendicitisDataset(split = split_name)
    loader = DataLoader(dataset, batch_size = 4, shuffle = False, num_workers = 0)
    predicted, true, diagnoses, patients = [], [], [], []
    with torch.inference_mode():
        for images, diagnosis, concepts, patient_ids in loader:
            predicted.append(torch.sigmoid(concept_model(images)).numpy())
            true.append(concepts.numpy())
            diagnoses.extend(diagnosis.tolist())
            patients.extend(patient_ids.tolist())
    return np.concatenate(predicted), np.concatenate(true), np.array(diagnoses), np.array(patients)

# Patient level: average over all images of a patient, as in the CNN.
def by_patient(values, patients):
    return pd.DataFrame(values).groupby(patients).mean().to_numpy()

def summarize(images):
    predicted, true, diagnoses, patients = images
    return {"patient_id": np.unique(patients),
            "predicted_concepts": by_patient(predicted, patients),
            "true_concepts": by_patient(true, patients).round().astype(int),
            "diagnosis": by_patient(diagnoses, patients)[:, 0].round().astype(int),
            "p_appendicitis": by_patient(diagnose(predicted), patients)[:, 0]}

print("\n--- Predicting images ---")
val_images = predict_images("val")
val = summarize(val_images)
eval_images = predict_images("test") if split == "test" else val_images
data = summarize(eval_images)

# STEP 3: CHOOSE EVERY THRESHOLD ON VALIDATION
fpr, tpr, thresholds = roc_curve(val["diagnosis"], val["p_appendicitis"])
diagnosis_threshold = thresholds[np.where(tpr >= TARGET_SENSITIVITY)[0][0]]

def precision_recall_f1(true, predicted):
    tp = int((predicted & (true == 1)).sum())
    precision = tp / max(int(predicted.sum()), 1)
    recall = tp / max(int((true == 1).sum()), 1)
    f1 = 2 * precision * recall / (precision + recall) if tp > 0 else 0.0
    return precision, recall, f1

def best_f1_threshold(true, probabilities):
    candidates = np.unique(probabilities)
    scores = [precision_recall_f1(true, probabilities >= c)[2] for c in candidates]
    return candidates[int(np.argmax(scores))]

# STEP 4: CONCEPT RESULTS
rows = []
for i, concept in enumerate(CONCEPT_COLUMNS):
    threshold = best_f1_threshold(val["true_concepts"][:, i], val["predicted_concepts"][:, i])
    true, probabilities = data["true_concepts"][:, i], data["predicted_concepts"][:, i]
    precision, recall, f1 = precision_recall_f1(true, probabilities >= threshold)
    auroc = roc_auc_score(true, probabilities) if len(np.unique(true)) == 2 else float("nan")
    rows.append({"concept": concept, "positive_patients": int(true.sum()), "auroc": auroc,
                 "precision": precision, "recall": recall, "f1": f1,
                 "always_yes_f1": 2 * true.sum() / (len(true) + true.sum()), "threshold": threshold})
concept_table = pd.DataFrame(rows)
macro = concept_table[["auroc", "precision", "recall", "f1", "always_yes_f1"]].mean()
concept_table = pd.concat([concept_table, pd.DataFrame([{"concept": "MACRO AVERAGE", **macro}])], ignore_index = True)

# STEP 5: DIAGNOSIS RESULTS, WITH 95% CONFIDENCE INTERVALS
y, p = data["diagnosis"], data["p_appendicitis"]

def diagnosis_metrics(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels = [0, 1]).ravel()
    return np.array([roc_auc_score(y, p), tp / (tp + fn), tn / (tn + fp), 2 * tp / (2 * tp + fp + fn)])

# Resample patients with replacement. Samples with only one class cannot give an AUROC.
rng = np.random.default_rng(42)
samples = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAP_SAMPLES)]
samples = [s for s in samples if len(np.unique(y[s])) == 2]
boot = np.array([diagnosis_metrics(y[s], p[s], diagnosis_threshold) for s in samples])
low, high = np.percentile(boot, [2.5, 97.5], axis = 0)
diagnosis_table = pd.DataFrame({"metric": ["AUROC", "Sensitivity", "Specificity", "F1-score"],
                                "value": diagnosis_metrics(y, p, diagnosis_threshold),
                                "ci95_low": low, "ci95_high": high})
cm = confusion_matrix(y, p >= diagnosis_threshold, labels = [0, 1])

# False positives and false negatives of patients with one image or several.
prediction = (p >= diagnosis_threshold).astype(int)
n_images = np.unique(eval_images[3], return_counts = True)[1]
errors_by_images = pd.DataFrame([
    {"images": label, "patients": int(group.sum()),
     "false_positives": int((group & (prediction == 1) & (y == 0)).sum()),
     "false_negatives": int((group & (prediction == 0) & (y == 1)).sum())}
    for label, group in [("one", n_images == 1), ("several", n_images > 1)]])

# STEP 6: COMPARISON WITH THE CNN, ON THE SAME PATIENTS
cnn_p = None
if split == "test" and cnn_predictions_path.is_file():
    cnn = pd.read_csv(cnn_predictions_path).set_index("patient_id")
    if set(cnn.index) != set(data["patient_id"]) or (cnn.loc[data["patient_id"], "diagnosis"].to_numpy() != y).any():
        raise RuntimeError("The CNN file does not contain the same test patients and diagnoses.")
    cnn_p = cnn.loc[data["patient_id"], "p_appendicitis"].to_numpy()
    difference = [roc_auc_score(y[s], p[s]) - roc_auc_score(y[s], cnn_p[s]) for s in samples]
    diagnosis_table = pd.concat([diagnosis_table, pd.DataFrame([
        {"metric": "CNN AUROC", "value": roc_auc_score(y, cnn_p),
         "ci95_low": np.percentile([roc_auc_score(y[s], cnn_p[s]) for s in samples], 2.5),
         "ci95_high": np.percentile([roc_auc_score(y[s], cnn_p[s]) for s in samples], 97.5)},
        {"metric": "CBM minus CNN AUROC", "value": roc_auc_score(y, p) - roc_auc_score(y, cnn_p),
         "ci95_low": np.percentile(difference, 2.5), "ci95_high": np.percentile(difference, 97.5)}])], ignore_index = True)

# STEP 7: INTERVENTIONS. Replace predicted concepts with the true ones, one more each time, in random order.
predicted, true, _, patients = eval_images
curves = []
for _ in range(INTERVENTION_ORDERS):
    corrected, curve = predicted.copy(), [roc_auc_score(y, p)]
    for i in rng.permutation(len(CONCEPT_COLUMNS)):
        corrected[:, i] = true[:, i]
        curve.append(roc_auc_score(y, by_patient(diagnose(corrected), patients)[:, 0]))
    curves.append(curve)
curves = np.array(curves)
interventions = pd.DataFrame({"concepts_corrected": range(len(CONCEPT_COLUMNS) + 1), "mean_auroc": curves.mean(axis = 0),
                              "p10_auroc": np.percentile(curves, 10, axis = 0), "p90_auroc": np.percentile(curves, 90, axis = 0)})

# STEP 8: SHOW AND SAVE
name = "TEST" if split == "test" else "VALIDATION (check only, not a final result)"
print(f"\n===== RESULTS ON {name}: {len(patients)} images, {len(y)} patients =====")
print("\n--- Concepts (patient level) ---")
print(concept_table.round(3).to_string(index = False, na_rep = ""))
print(f"\n--- Diagnosis (patient level, threshold {diagnosis_threshold:.3f} chosen on validation) ---")
print(diagnosis_table.round(3).to_string(index = False))
print("\nConfusion matrix:")
print(pd.DataFrame(cm, index = ["True: no", "True: yes"], columns = ["Predicted: no", "Predicted: yes"]))
print("\n--- Errors by number of images per patient ---")
print(errors_by_images.to_string(index = False))
print("\n--- Interventions ---")
print(interventions.round(3).to_string(index = False))
if split == "test" and cnn_p is None:
    print("\nCNN comparison skipped, file not found:", cnn_predictions_path)

concept_table.to_csv(results_dir / "concept_metrics.csv", index = False)
diagnosis_table.to_csv(results_dir / "diagnosis_metrics.csv", index = False)
interventions.to_csv(results_dir / "interventions.csv", index = False)
image_table = pd.DataFrame({"patient_id": patients, "diagnosis": eval_images[2], "p_appendicitis": diagnose(predicted)})
image_table.to_csv(results_dir / "image_predictions.csv", index = False)
patient_table = pd.DataFrame({"patient_id": data["patient_id"], "diagnosis": y,
                              "n_images": n_images, "p_appendicitis": p,
                              "prediction": prediction})
for i, concept in enumerate(CONCEPT_COLUMNS):
    patient_table[f"{concept}_true"] = data["true_concepts"][:, i]
    patient_table[f"{concept}_predicted"] = data["predicted_concepts"][:, i]
patient_table.to_csv(results_dir / "patient_predictions.csv", index = False)

title = "test" if split == "test" else "validation"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#898781",
                     "grid.color": "#e1e0d9", "axes.axisbelow": True, "legend.frameon": False})

fig, ax = plt.subplots(figsize = (5, 5))
ax.plot([0, 1], [0, 1], color = "#898781", linewidth = 1, linestyle = "--", label = "Guessing (0.50)")
for label, scores, color in [("CBM", p, CBM_COLOR), ("CNN", cnn_p, CNN_COLOR)]:
    if scores is not None:
        x_values, y_values, _ = roc_curve(y, scores)
        ax.plot(x_values, y_values, color = color, linewidth = 2, label = f"{label} (AUROC {roc_auc_score(y, scores):.2f})")
ax.set(xlabel = "False positive rate", ylabel = "True positive rate", title = f"ROC curve ({title}, {len(y)} patients)")
ax.grid(True)
ax.legend(loc = "lower right")
fig.savefig(results_dir / "roc_curve.png", dpi = 200, bbox_inches = "tight")

fig, ax = plt.subplots(figsize = (4.5, 4))
ax.imshow(cm, cmap = "Blues", vmin = 0)
for row in range(2):
    for column in range(2):
        ax.text(column, row, cm[row, column], ha = "center", va = "center", fontsize = 16,
                color = "white" if cm[row, column] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["No appendicitis", "Appendicitis"])
ax.set_yticks([0, 1], ["No appendicitis", "Appendicitis"], rotation = 90, va = "center")
ax.set(xlabel = "Predicted", ylabel = "True", title = f"CBM confusion matrix ({title})")
fig.savefig(results_dir / "confusion_matrix.png", dpi = 200, bbox_inches = "tight")

fig, ax = plt.subplots(figsize = (6, 4))
x = interventions["concepts_corrected"]
ax.fill_between(x, interventions["p10_auroc"], interventions["p90_auroc"], color = CBM_COLOR, alpha = 0.15, linewidth = 0,
                label = "10th to 90th percentile of random orders")
ax.plot(x, interventions["mean_auroc"], color = CBM_COLOR, linewidth = 2, marker = "o", markersize = 6, label = "Mean")
ax.set(xlabel = "Concepts replaced with their true value", ylabel = "Diagnosis AUROC",
       title = f"Effect of correcting concepts ({title})", xticks = list(x))
ax.grid(True, axis = "y")
ax.legend(loc = "best")
fig.savefig(results_dir / "interventions.png", dpi = 200, bbox_inches = "tight")
print("\nTables and figures saved to:", results_dir)
