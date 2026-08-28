from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from config import CLASS_NAMES, RESULTS_DIR
from evaluate import evaluate


def save_confusion_matrix():
    _, _, matrix = evaluate()

    fig, ax = plt.subplots(figsize=(10, 8))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )
    display.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title("CIFAR-10 Confusion Matrix — MobileNetV3-Small")
    fig.tight_layout()

    output_path = RESULTS_DIR / "confusion_matrix.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    accuracy = np.trace(matrix) / np.clip(matrix.sum(), 1, None)
    print(f"Saved {output_path}")
    print(f"Overall accuracy from matrix: {100.0 * accuracy:.2f}%")
    return output_path


if __name__ == "__main__":
    save_confusion_matrix()
