from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import time

import torch
from PIL import Image

from config import BEST_MODEL_PATH, CLASS_NAMES, DEVICE
from data import get_inference_transform
from evaluate import load_trained_model


def predict_image(image, model=None):
    if model is None:
        model = load_trained_model(BEST_MODEL_PATH)

    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    elif not isinstance(image, Image.Image):
        image = Image.fromarray(image).convert("RGB")

    transform = get_inference_transform()
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    latency_ms = (time.perf_counter() - start) * 1000
    label = CLASS_NAMES[prediction.item()]
    confidence_pct = confidence.item() * 100
    scores = {
        CLASS_NAMES[i]: float(probabilities[0, i] * 100)
        for i in range(len(CLASS_NAMES))
    }
    return {
        "label": label,
        "confidence": confidence_pct,
        "latency_ms": latency_ms,
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict a CIFAR-10 class from an image")
    parser.add_argument("image", nargs="?", help="Path to an image file")
    args = parser.parse_args()

    if not args.image:
        print("Usage: python src/predict.py image.jpg")
        sys.exit(1)

    result = predict_image(args.image)
    print(f"Prediction: {result['label']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Inference: {result['latency_ms']:.2f} ms")


if __name__ == "__main__":
    main()
