# STEP 1: LOAD THE DATA

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from src.common.shared_dataset import AppendicitisDataset


# 1.1 Create the datasets for validation and test

val_ds = AppendicitisDataset("val")     
test_ds = AppendicitisDataset("test")    


# 1.2 Build them in DataLoaders

BATCH_SIZE = 4

val_loader = DataLoader(
    val_ds, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=0
)
test_loader = DataLoader(
    test_ds, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=0
)


# STEP 2: LOAD THE TRAINED MODEL

# 2.1 Path to the saved model

project_dir = Path(__file__).resolve().parents[2]
best_model_path = project_dir / "models" / "cnn_best.pth"


# 2.2 Build the same model as the one used in the training but without the trained weights that will be loaded then

model = resnet18(weights=None)                     
model.fc = nn.Linear(model.fc.in_features, 2)     


# 2.3 Load the trained weights

train_results = torch.load(best_model_path)   
model.load_state_dict(train_results["model_state_dict"])     
model.eval()                                       

print("\nLoaded model")
print("Best epoch:", train_results["epoch"])
print(f"Validation AUROC at that epoch: {train_results['val_auroc']:.3f}")


# STEP 3: PREDICTIONS PER IMAGE AND PER PATIENT

# Return two tables: one for the images results and one for the patients results

def predict(model, loader, dataset):
   
    all_patient_ids = []
    all_diagnoses = []
    all_probabilities = []

    with torch.no_grad():
        for images, diagnoses, _, patient_ids in loader:
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)[:, 1]      # As in train_cnn, probability of having appendicitis

            all_patient_ids.extend(patient_ids.tolist())
            all_diagnoses.extend(diagnoses.tolist())
            all_probabilities.extend(probabilities.tolist())


    # Table of results for the images. One row per image. Columns: patient ID, image path, diagnosis and probability of appendicitis

    image_results = pd.DataFrame({
        "patient_id": all_patient_ids,
        "image_path": dataset.data["cropped_path"].tolist(),
        "diagnosis": all_diagnoses,
        "p_appendicitis": all_probabilities
    })

    # Table of results for patients. One row per patient. Columns: diagnosis, number of images, probability of appendicitis

    patient_results = image_results.groupby("patient_id", as_index=False).agg(      # Group the patients
        diagnosis=("diagnosis", "first"),                                           # The patient has the same diagnosis, keep the first one
        n_images=("image_path", "count"),                                           # Count how many images a patient has
        p_appendicitis=("p_appendicitis", "mean")                                   # The prob of appendicitis will be the mean of all its prob
    )

    return image_results, patient_results


val_images, val_patients = predict(model, val_loader, val_ds)                       # Table for validation
test_images, test_patients = predict(model, test_loader, test_ds)                   # Table for test

print("\nPredictions for validation and test")
print(f"Validation: {len(val_images)} images, {len(val_patients)} patients")
print(f"Test: {len(test_images)} images, {len(test_patients)} patients")


# STEP 4: CHOOSE THE DECISION THRESHOLD 

# It is necessary to choose the decision threshold from which the probability of appendicitis will be classified as TRUE HAVING APPENDICITIS
# The decision of the threshold will be based on the validation and a target recall (sensitivity)

TARGET_SENSITIVITY = 0.90

# fpr: false positive rate, rate of patients that do not have appendicitis but it is classified as having
# fpr = false positive / actual negative 
# tpr: true positive rate, have appendicitis and it is well classified. The same as the recall 
# tpr = true positive / actual positives

fpr, tpr, thresholds = roc_curve(val_patients["diagnosis"], val_patients["p_appendicitis"])   # Order the threshold (highest to lower) and gives its fpr and tpr
best_index = np.where(tpr >= TARGET_SENSITIVITY)[0][0]      # Save the index of the first threshold (bigger one) that reaches the target sensitivity (tpr)
THRESHOLD = thresholds[best_index]

print("\nDecision threshold")
print(f"Threshold: {THRESHOLD:.3f}")
print(f"Validation sensitivity: {tpr[best_index]:.3f}")
print(f"Validation specificity: {1 - fpr[best_index]:.3f}")


# STEP 5: FINAL METRICS ON THE TEST SET

# 5.1 Apply the threshold

y_true = test_patients["diagnosis"]           # the diagnosis of each patient of the test
p_test = test_patients["p_appendicitis"]      # the probability of having appendicitis of each patient of the test

y_pred = (p_test >= THRESHOLD).astype(int)     # 1 = appendicitis, 0 = no appendicitis
test_patients["prediction"] = y_pred           # Create a new column called prediction in the table "test_patients"

# 5.2 Confusion matrix

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

tn = cm[0, 0]      # True negatives
fp = cm[0, 1]      # False positives
fn = cm[1, 0]      # False negatives
tp = cm[1, 1]      # True positives

# 5.3 Metrics

auroc = roc_auc_score(y_true, p_test)          
sensitivity = tp / (tp + fn)                   # Rate of patients with appendicitis correctly detected
specificity = tn / (tn + fp)                   # Rate of patients without appendicitis correctly classified
f1 = 2 * tp / (2 * tp + fp + fn)               


cm_table = pd.DataFrame(cm, index=["True: no", "True: yes"], columns=["Predicted: no", "Predicted: yes"])

print("\nConfusion matrix:")
print(cm_table)



print("\nTest results")
print(f"AUROC:       {auroc:.3f}")
print(f"Sensitivity: {sensitivity:.3f}")
print(f"Specificity: {specificity:.3f}")
print(f"F1-score:    {f1:.3f}")



# STEP 6: SAVE THE RESULTS

# 6.1 Output folders

results_dir = project_dir / "results"
figures_dir = results_dir / "cnn_figures"
figures_dir.mkdir(parents=True, exist_ok=True)


# 6.2 Tables

test_images.to_csv(results_dir / "cnn_image_predictions.csv", index=False)
test_patients.to_csv(results_dir / "cnn_patient_predictions.csv", index=False)

results = pd.DataFrame({
    "metric": ["AUROC", "Sensitivity", "Specificity", "F1-score", "Threshold"],
    "value": [auroc, sensitivity, specificity, f1, THRESHOLD]
})
results.to_csv(results_dir / "cnn_test_metrics.csv", index=False)



print("\nResults saved to:", results_dir)

plt.show()
