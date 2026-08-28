from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASS_NAMES,
    DEVICE,
)
from data import get_dataloaders
from model import create_model


def load_trained_model(weights_path=BEST_MODEL_PATH):
    if not Path(weights_path).exists():
        raise FileNotFoundError(
            f"No trained weights at {weights_path}. Train first with: python src/train.py"
        )

    model = create_model()
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


@torch.no_grad()
def collect_predictions(model, loader):
    all_predictions = []
    all_labels = []

    for images, labels in loader:
        images = images.to(DEVICE)
        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

    return all_labels, all_predictions


def evaluate(weights_path=BEST_MODEL_PATH):
    print("Using device:", DEVICE)

    _, test_loader = get_dataloaders(BATCH_SIZE)
    model = load_trained_model(weights_path)
    all_labels, all_predictions = collect_predictions(model, test_loader)

    print("\nClassification Report:\n")
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=CLASS_NAMES,
            digits=4,
        )
    )

    matrix = confusion_matrix(all_labels, all_predictions)
    print("\nConfusion Matrix:\n")
    print(matrix)
    return all_labels, all_predictions, matrix


if __name__ == "__main__":
    evaluate()
