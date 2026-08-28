from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn

from config import BEST_MODEL_PATH, DEVICE, QUANTIZED_MODEL_PATH
from evaluate import load_trained_model
from model import create_model


def quantize_dynamic(weights_path=BEST_MODEL_PATH, output_path=QUANTIZED_MODEL_PATH):
    """
    Dynamic INT8 quantization of Linear layers.

    This is a CPU-friendly first optimization step. Convolution layers remain FP32
    unless a later static/FX or ONNX Runtime quantization pass is added.
    """
    model = load_trained_model(weights_path)
    model = model.to("cpu")
    model.eval()

    quantized = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    torch.save(quantized.state_dict(), output_path)
    print(f"Saved dynamically quantized model to {output_path}")
    return quantized


def load_quantized_model(path=QUANTIZED_MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No quantized weights at {path}. Run: python src/quantize.py"
        )
    model = create_model(pretrained=False).to("cpu")
    model.eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    quantized.load_state_dict(torch.load(path, map_location="cpu"))
    quantized.eval()
    return quantized


if __name__ == "__main__":
    if DEVICE.type != "cpu":
        print("Dynamic quantization will still run on CPU for the quantized artifact.")
    quantize_dynamic()
