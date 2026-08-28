import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from config import CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES
from model import create_baseline_cnn, create_model


def test_mobilenet_output_shape():
    model = create_model(pretrained=False)
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    output = model(x)
    assert output.shape == (2, NUM_CLASSES)


def test_baseline_cnn_output_shape():
    model = create_baseline_cnn()
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    output = model(x)
    assert output.shape == (2, NUM_CLASSES)


def test_class_count():
    assert len(CLASS_NAMES) == NUM_CLASSES == 10
