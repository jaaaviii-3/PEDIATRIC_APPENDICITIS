# The CBM will be programmed step by step.
# We follow the original papers architecture so that we first use a ResNet-18 network to predict the 9 medical concept values and then we pass these 9 inputs to a small neural network (5 hidden units) to get the diagnosis prediction.
# This script only creates the net architecture so that it can be imported from other scripts later for training and predictions.
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from src.common.shared_dataset import AppendicitisDataset

# ResNet-18 CONCEPT PREDICTOR.
# The architecture is loaded as a Python class
class ConceptPredictor(nn.Module):
    # We first define the architecture changing only the classification head.
    def __init__(self):
        super().__init__()
        # Original ResNet-18 architecture
        self.encoder = resnet18(weights = ResNet18_Weights.IMAGENET1K_V1)
        # We replace the classification head (1000 outputs for ImageNet) with our classification head (9 outputs).
        self.encoder.fc = nn.Linear(self.encoder.fc.in_features, 9)
    # We now define the forward image processing through the net.
    def forward(self, images):
        return self.encoder(images)

# DIAGNOSIS PREDICTOR.
# It only receives the 9 concept probabilities, never the image.
class DiagnosisPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        # 9 concepts -> 5 hidden units -> 1 output (appendicitis logit).
        self.layers = nn.Sequential(
            nn.Linear(9, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )
    def forward(self, concept_probabilities):
        return self.layers(concept_probabilities).squeeze(1)

if __name__ == "__main__":
    dataset = AppendicitisDataset(split = "train", return_observed_mask = True)
    image, diagnosis, concepts, patient_id, observed = dataset[0]
    model = ConceptPredictor()
    model.eval()
    batch_image = image.unsqueeze(0)
    with torch.inference_mode():
        concept_logits = model(batch_image)
        concept_probabilities = torch.sigmoid(concept_logits)

    assert concept_logits.shape == (1, 9)
    assert torch.isfinite(concept_logits).all()

    # We now calculate the prediction loss of the 9 concepts. As we have 9 binary labels we will use binary cross entropy. To consider also the sigmoid transformation we will use BCEWithLogitsLoss.
    criterion = nn.BCEWithLogitsLoss()
    concept_targets = concepts.unsqueeze(0)
    concept_loss = criterion(concept_logits, concept_targets)
    print("\n--- Concept loss verification ---")
    print("Predicted logits shape:", concept_logits.shape)
    print("Ground-truth concepts shape:", concept_targets.shape)
    print("Concept loss:", concept_loss.item())
    assert torch.isfinite(concept_loss).all()
    print("\nConcept predictor forward pass successful!")

            