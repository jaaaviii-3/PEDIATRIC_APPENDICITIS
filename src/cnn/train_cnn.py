
# train_cnn.py — ResNet-18 baseline for pediatric appendicitis

# STEP 1 — LOAD THE DATA

import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import roc_auc_score
from pathlib import Path
import matplotlib.pyplot as plt

import time
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# shared_dataset already applies CLAHE, scaling to [0, 1], 3 channels and ImageNet normalisation. This load the data prepared

from src.common.shared_dataset import AppendicitisDataset


# 1.1 Fix the random seed (reproducibility)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# 1.2 Create the datasets for train and validation

train_ds = AppendicitisDataset("train")  # take the examples which split column in the dataset is train
val_ds = AppendicitisDataset("val")      # take the examples which split column in the dataset is val


# 1.3 Wrap them in DataLoaders

BATCH_SIZE = 4

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,                                       # random order every epoch
    num_workers=0,                                     
    generator=torch.Generator().manual_seed(SEED)       # same "random" order every run because of the seed
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,                                      # validation: always the same order
    num_workers=0
)

# The loaders have 4 outputs, obtained of the dataset: image, diagnosis, concepts and patient ID


# STEP 2: BUILD THE CNN

# 2.1 Load ResNet-18 with ImageNet pretrained weights

model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

# 2.2 Change the final layer: from 1000 ImageNet classes to 2 diagnosis classes

num_classes = 2   # 0 = no appendicitis, 1 = appendicitis

# model.fc obtain the fully connected layer of the model
# nn.Linear(number of features, number of classes) is the construction of the fully connected layer, it creates a fully connected layer that
#receives (number of features) inputs and give (number of classes) outputs
# nn.Linear(number of features, number of classes) change the original layer to the one specified. Before: (512, 1000). Now: (512, 2)

model.fc = nn.Linear(model.fc.in_features, num_classes)    # in_features collect the number of features before the fully connected layer

# Since the fully connected layer has been changed, the weights are not anymore the ones pretrained of the resnet 
# The new weights need to be learned

print("\n New final layer")
print(model.fc)

# 2.3 Count the parameters

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
new_layer_params = sum(p.numel() for p in model.fc.parameters())

print("\n--- Model size ---")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Parameters in the new final layer: {new_layer_params:,}")


# STEP 3: LOSS AND OPTIMIZER

# 3.1 Loss function

loss_function = nn.CrossEntropyLoss()  
# Loss will be calculated for each of the values in the batch, then a mean will be made and that is the loss value given

# 3.2 Optimizer

LEARNING_RATE = 1e-4
# Since the network already knows about the weights (they come from ImageNet) it is important to be careful in the new learning
# For that reason, a small learning rate is chosen, weights will be updated in small steps
 
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# STEP 4: TRAINING OF ONE EPOCH

def train_one_epoch(model, loader, loss_function, optimizer):
    

    model.train()                     

    running_loss = 0.0                # sum of the losses of all images seen
    n_images = 0                      # number of images seen

    for images, diagnoses, _, _ in loader:           # For the CNN we only need from the DataLoader the images and their diagnosis

        optimizer.zero_grad()                        # 1. clear the old gradients from other batches because PyTorch accumulates them
        logits = model(images)                       # 2. see the image and give 2 scores per image, the first for no appendicitis, second appendicitis
        loss = loss_function(logits, diagnoses)      # 3. obtain the loss between the predicted value (logit) and the actual one (diagnoses). The result is the mean of the batch
        loss.backward()                              # 4. compute the gradients
        optimizer.step()                             # 5. update the weights

        running_loss = running_loss + loss.item() * images.size(0) 
        # Multiplies the mean loss of the batch by the number of components in the batch and it is the
        # total loss obtained in the whole batch. It is an accumulative value. Obtains the accumulative loss of the elements of the epoch
        n_images = n_images + images.size(0)        # It gives the total number of images in the Loader. It is the number of train samples.


    # The final result is the training loss of the epoch, what is the loss of "each" element of the training set in that epoch, obtained as a mean: 
    # (the total loss of the whole training set)/(the number of elements in the training set)  

    return running_loss / n_images                  
                                             

# STEP 5: EVALUATION ON THE VALIDATION SET

def evaluate(model, loader, loss_function):
    """Evaluate the model on a loader and return the mean loss and the patient-level AUROC."""

    model.eval()                     

    running_loss = 0.0
    n_images = 0

    # It has been established that the probability of appendicitis of each patient will be the mean of the result obtained in 
    # each of its images, as there are more than one image per patient. To do that, the patient ID is needed

    all_patient_ids = []             
    all_diagnoses = []               
    all_probabilities = []           # Predicted probability of appendicitis of every image

    with torch.no_grad():            # During the validation there is no learning: gradients are not needed

        for images, diagnoses, _, patient_ids in loader:           # The concepts are not necessary

            logits = model(images)
            loss = loss_function(logits, diagnoses)

            running_loss = running_loss + loss.item() * images.size(0)
            n_images = n_images + images.size(0)

            probabilities = torch.softmax(logits, dim=1)[:, 1] # Use softmax to transform the logit and get the probability of having appendicitis

            # Now, it is made a list with the results: patient ID, its actual diagnoses and the calculated probability of having appendicitis

            all_patient_ids.extend(patient_ids.tolist())
            all_diagnoses.extend(diagnoses.tolist())
            all_probabilities.extend(probabilities.tolist())

    mean_loss = running_loss / n_images     # The loss of each epoch of the validation

    # Obtain the mean probability of all the images of each patient
    image_results = pd.DataFrame({
        "patient_id": all_patient_ids,
        "diagnosis": all_diagnoses,
        "p_appendicitis": all_probabilities
    })

    # Group by patient and obtain the mean probability of having appendicitis of each one

    patient_results = image_results.groupby("patient_id").agg(
        diagnosis=("diagnosis", "first"),         # Since all images of the same patient have the same diagnosis, just the first diagnoses is kept
        p_appendicitis=("p_appendicitis", "mean") # The probability of having appendicitis of each patient is obtained as the mean of the 
                                                  # probability of each of its images
    )


    # Obtain the AUROC using the diagnosis and the probability of having appendicitis of each patient

    auroc = roc_auc_score(patient_results["diagnosis"], patient_results["p_appendicitis"])   

    return mean_loss, auroc


# STEP 6: TRAINING LOOP OVER ALL EPOCHS

# 6.1 Settings and output folders

NUM_EPOCHS = 15

# Directories

project_dir = Path(__file__).resolve().parents[2]      # Project root (the folder that contains src and data)
models_dir = project_dir / "models"                       # Path to the folder "models"
results_dir = project_dir / "results"                     # Path to the folder "results"
figures_dir = results_dir / "cnn_figures"                 # Path to the folder "cnn_figures" inside "results"

for folder in [models_dir, results_dir, figures_dir]:
    folder.mkdir(parents=True, exist_ok=True)             # Creation of the folder if it does not exist yet

best_model_path = models_dir / "cnn_best.pth"             # Path to where the best model will be saved


# 6.2 Train, validate and save the best model

history = []                  # One row of results per epoch
best_val_auroc = 0.0
best_epoch = 0
training_start = time.perf_counter()

for epoch in range(1, NUM_EPOCHS + 1):            # Loop to train and validate all the epochs

    epoch_start = time.perf_counter()

    train_loss = train_one_epoch(model, train_loader, loss_function, optimizer)
    val_loss, val_auroc = evaluate(model, val_loader, loss_function)

    epoch_minutes = (time.perf_counter() - epoch_start) / 60

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_auroc": val_auroc,
        "minutes": epoch_minutes
    })

    message = (f"Epoch {epoch:2d}/{NUM_EPOCHS} | train loss {train_loss:.3f} | "
               f"val loss {val_loss:.3f} | val AUROC {val_auroc:.3f} | {epoch_minutes:.1f} min")

    # Save the model only when the validation AUROC improves
    if val_auroc > best_val_auroc:
        best_val_auroc = val_auroc
        best_epoch = epoch
        torch.save({
            "model_state_dict": model.state_dict(),           # Trained weights
            "epoch": epoch,
            "val_auroc": val_auroc,
            "val_loss": val_loss,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS
        }, best_model_path)
        

    print(message)

total_minutes = (time.perf_counter() - training_start) / 60

print(f"Training finished in {total_minutes:.1f} min")
print(f"Best epoch: {best_epoch} (val AUROC {best_val_auroc:.3f})")
print("Best model saved to:", best_model_path)


# 6.3 Save the training history

history = pd.DataFrame(history)
history_path = results_dir / "cnn_history.csv"
history.to_csv(history_path, index=False)
print("History saved to:", history_path)


# 6.4 Learning curves

TRAIN_COLOR = "#257de0"     # blue
VAL_COLOR = "#f47230"       # orange (validation is orange in both panels)

fig, (ax_loss, ax_auroc) = plt.subplots(1, 2, figsize=(11, 4))

# Left: training and validation loss
ax_loss.plot(history["epoch"], history["train_loss"], color=TRAIN_COLOR, linewidth=2, marker="o", label="Train")
ax_loss.plot(history["epoch"], history["val_loss"], color=VAL_COLOR, linewidth=2, marker="o", label="Validation")
ax_loss.set_title("Training and validation loss per epoch")
ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Cross-entropy loss")
ax_loss.legend()

# Right: validation AUROC, with the best epoch marked
ax_auroc.plot(history["epoch"], history["val_auroc"], color=VAL_COLOR, linewidth=2, marker="o")
ax_auroc.axvline(best_epoch, color="gray", linestyle="--", linewidth=1,
                 label=f"Best epoch {best_epoch} (AUROC {best_val_auroc:.3f})")
ax_auroc.set_ylim(min(0.5, history["val_auroc"].min() - 0.05), 1.01)
ax_auroc.set_title("Validation AUROC per epoch (patient level)")
ax_auroc.set_xlabel("Epoch")
ax_auroc.set_ylabel("AUROC")
ax_auroc.legend(loc="lower right")

for ax in (ax_loss, ax_auroc):
    ax.grid(alpha=0.3)
    ax.set_xticks(history["epoch"])

fig.tight_layout()
figure_path = figures_dir / "cnn_learning_curves.png"
fig.savefig(figure_path, dpi=200)
print("Figure saved to:", figure_path)

plt.show()
