from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import os
import time

import torch

from config import BEST_MODEL_PATH, DEVICE, IMAGE_SIZE, MODEL_DIR
from model import create_model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


@torch.no_grad()
def measure_latency(model, image_size=IMAGE_SIZE, warmup=20, iterations=100):
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, device=DEVICE)

    for _ in range(warmup):
        model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    average_latency_ms = ((time.perf_counter() - start) / iterations) * 1000
    fps = 1000.0 / average_latency_ms if average_latency_ms > 0 else 0.0
    return average_latency_ms, fps


def benchmark(weights_path=BEST_MODEL_PATH, pretrained=True):
    print("Using device:", DEVICE)

    model = create_model(pretrained=pretrained)
    if Path(weights_path).exists():
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        print(f"Loaded weights: {weights_path}")
    else:
        print(
            f"No trained weights at {weights_path}. "
            "Benchmarking randomly initialized head / architecture only."
        )

    model = model.to(DEVICE)
    parameters = count_parameters(model)
    print(f"Parameters: {parameters:,}")

    if Path(weights_path).exists():
        size_mb = file_size_mb(weights_path)
        print(f"Model size: {size_mb:.2f} MB")
    else:
        size_mb = None
        print("Model size: n/a (weights file missing)")

    latency_ms, fps = measure_latency(model)
    print(f"Latency: {latency_ms:.2f} ms")
    print(f"FPS: {fps:.2f}")

    return {
        "model": "MobileNetV3-Small",
        "parameters": parameters,
        "size_mb": size_mb,
        "latency_ms": latency_ms,
        "fps": fps,
        "device": str(DEVICE),
        "weights": str(weights_path) if Path(weights_path).exists() else None,
    }


if __name__ == "__main__":
    benchmark()
