from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch

from benchmark import count_parameters, file_size_mb, measure_latency
from config import (
    BASELINE_MODEL_PATH,
    BEST_MODEL_PATH,
    DEVICE,
    METRICS_PATH,
    QUANTIZED_MODEL_PATH,
    RESULTS_DIR,
)
from model import create_baseline_cnn, create_model


def _safe_load(model, path):
    if Path(path).exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return True
    return False


def _row(name, model, weights_path):
    model = model.to(DEVICE)
    loaded = _safe_load(model, weights_path)
    latency_ms, fps = measure_latency(model)
    return {
        "model": name,
        "accuracy": "TBD",
        "parameters": count_parameters(model),
        "size_mb": file_size_mb(weights_path) if Path(weights_path).exists() else None,
        "latency_ms": round(latency_ms, 3),
        "fps": round(fps, 2),
        "weights_loaded": loaded,
        "device": str(DEVICE),
    }


def compare_models():
    print("Using device:", DEVICE)
    print(
        "Accuracy stays TBD until each model is trained and evaluated. "
        "Do not treat placeholder values as experimental results."
    )

    rows = [
        _row("Baseline CNN", create_baseline_cnn(), BASELINE_MODEL_PATH),
        _row("MobileNetV3-Small FP32", create_model(pretrained=False), BEST_MODEL_PATH),
    ]

    if Path(QUANTIZED_MODEL_PATH).exists():
        rows.append(
            {
                "model": "MobileNetV3-Small INT8 (dynamic)",
                "accuracy": "TBD",
                "parameters": rows[1]["parameters"],
                "size_mb": file_size_mb(QUANTIZED_MODEL_PATH),
                "latency_ms": "TBD",
                "fps": "TBD",
                "weights_loaded": True,
                "device": "cpu",
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(METRICS_PATH, index=False)
    print(frame.to_string(index=False))
    print(f"Saved {METRICS_PATH}")
    _save_comparison_charts(frame)
    return frame


def _bar(frame, column, title, ylabel, filename, color):
    plot_frame = frame.dropna(subset=[column]).copy()
    if plot_frame.empty or plot_frame[column].dtype == object:
        numeric = pd.to_numeric(plot_frame[column], errors="coerce")
        plot_frame[column] = numeric
        plot_frame = plot_frame.dropna(subset=[column])
    if plot_frame.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(plot_frame["model"], plot_frame[column], color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = RESULTS_DIR / filename
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def _save_comparison_charts(frame):
    _bar(frame, "latency_ms", "Latency Comparison", "ms", "latency_comparison.png", "#3b82f6")
    _bar(frame, "size_mb", "Model Size Comparison", "MB", "model_size_comparison.png", "#10b981")
    _bar(
        frame,
        "parameters",
        "Parameter Comparison",
        "Count",
        "parameter_comparison.png",
        "#8b5cf6",
    )


if __name__ == "__main__":
    compare_models()
