from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 10
EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
NUM_WORKERS = 0

# 224 matches ImageNet pretraining and is the intended path toward 90%+.
# Set to 32 for faster CPU smoke tests; accuracy will be substantially lower.
IMAGE_SIZE = 224

# CPU-friendly default. Increase to 128 on GPU if memory allows.
BATCH_SIZE = 32 if DEVICE.type == "cpu" else 128

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

BEST_MODEL_PATH = MODEL_DIR / "best_model.pth"
BASELINE_MODEL_PATH = MODEL_DIR / "baseline_cnn.pth"
QUANTIZED_MODEL_PATH = MODEL_DIR / "best_model_int8.pth"
ONNX_MODEL_PATH = MODEL_DIR / "best_model.onnx"
METRICS_PATH = RESULTS_DIR / "results.csv"
