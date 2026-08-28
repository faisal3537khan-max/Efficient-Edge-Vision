from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from config import BEST_MODEL_PATH, IMAGE_SIZE, ONNX_MODEL_PATH
from evaluate import load_trained_model


def export_onnx(
    weights_path=BEST_MODEL_PATH,
    output_path=ONNX_MODEL_PATH,
    image_size: int = IMAGE_SIZE,
    opset: int = 17,
):
    model = load_trained_model(weights_path)
    model = model.to("cpu")
    model.eval()

    dummy_input = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )
    print(f"Exported ONNX model to {output_path}")
    return output_path


if __name__ == "__main__":
    export_onnx()
