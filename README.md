# Efficient Edge Vision

**CIFAR-10 image classification on CPU** with MobileNetV3-Small: **95.66%** test accuracy, **5.95 MB** weights, **12.96 ms** latency (**77 FPS**).

A research-style edge-vision project: train, measure, and run a lightweight classifier in a Streamlit app (upload or camera).

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/faisal3537khan-max/Efficient-Edge-Vision?style=social)](https://github.com/faisal3537khan-max/Efficient-Edge-Vision/stargazers)

<p align="center">
  <img src="results/confusion_matrix.png" alt="CIFAR-10 confusion matrix" width="640">
</p>

## Results (measured, not claimed)

Official CIFAR-10 **test set: 10,000 images**. Device: **CPU** (no CUDA). Input size: **224×224**.

| Model | Accuracy | Parameters | Size | Latency | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | not trained | 94,986 | — | 49.26 ms | 20.30 |
| **MobileNetV3-Small FP32** | **95.66%** | 1,528,106 | **5.95 MB** | **12.96 ms** | **77.18** |

- Target was **90%+**. This run **exceeds** that.
- Cat recall after extra public pet photos: **93.2%** (was 91.1% after the 30-epoch CIFAR-only run).
- Strongest classes: automobile, frog, ship.
- Benchmark: `src/benchmark.py` (20 warmup + 100 timed iterations, batch size 1).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

Then open **http://localhost:8501**, upload a photo, or try a CIFAR-10 sample.

Train (CPU is slow; 30 epochs at 224×224 takes many hours):

```powershell
python src/train.py
python src/evaluate.py
python src/confusion_plot.py
python src/benchmark.py
```

## What’s inside

- **MobileNetV3-Small** transfer learning on CIFAR-10
- Streamlit app with **upload + camera**
- Training, evaluation, confusion matrix, size/latency/FPS scripts
- Extra cat/dog fine-tune from [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) (public web photos — not a Google Images scrape)
- ONNX export and INT8 quantization scripts

Weights (`.pth`) and datasets are **not** in git. Train locally, or place `models/best_model.pth` yourself.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 50,000 train + 10,000 test images, 10 classes:

`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

## Project structure

```text
app/          Streamlit UI
src/          train, evaluate, benchmark, predict
results/      confusion matrix and measured CSVs
docs/         research report
tests/        model tests
```

## License

MIT
