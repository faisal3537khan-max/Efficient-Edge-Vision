# Efficient Edge Vision

AI-powered lightweight computer vision system for studying the trade-off between image classification accuracy and computational efficiency.

90% accuracy was the **research target**. The numbers below are measured on this machine after **30 epochs**.

## Research question

How can a computer vision model be optimized for edge deployment while maintaining high image classification accuracy and reducing computational requirements?

## Hypothesis

A lightweight and optimized computer vision architecture can achieve approximately 90% or higher CIFAR-10 classification accuracy while substantially reducing model size and inference latency compared with a less optimized baseline.

## Features

- CIFAR-10 image classification (10 everyday object categories)
- MobileNetV3-Small transfer learning
- Baseline CNN comparison model
- Training, evaluation, and confusion-matrix plots
- Parameter, model-size, latency, and FPS benchmarks
- Streamlit app with image upload and camera capture
- ONNX export and dynamic INT8 quantization scripts

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 50,000 train and 10,000 test color images, 32×32 pixels, 10 classes:

airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

Images are resized to **224×224** before MobileNetV3 so ImageNet pretrained features can transfer.

## Model

Primary model: **MobileNetV3-Small** with a 10-class head.

Comparison models:

| Role | Architecture |
| --- | --- |
| Baseline | Small from-scratch CNN |
| Efficient | MobileNetV3-Small FP32 |
| Optimized | MobileNetV3-Small with dynamic INT8 Linear quantization |

## Results

Measured after **30 epochs** of MobileNetV3-Small fine-tuning on CIFAR-10 (CPU, PyTorch 2.13.0+cpu, input 224×224). The 90% accuracy target is **met**.

| Model | Accuracy | Parameters | Size | Latency | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | not trained | 94,986 | — | 49.26 ms | 20.30 |
| MobileNetV3-Small FP32 | **95.96%** | 1,528,106 | 5.95 MB | 12.96 ms | 77.18 |
| MobileNetV3-Small INT8 | TBD | TBD | TBD | TBD | TBD |

- Test set: 10,000 CIFAR-10 images (`src/evaluate.py`, `src/confusion_plot.py`)
- Efficiency: `src/benchmark.py` (20 warmup + 100 timed iterations, batch size 1)
- Weakest class recalls: cat 91.1%, dog 92.9% (they still confuse with each other)
- Strongest class recalls: automobile 98.5%, frog 98.1%, ship 97.5%
- Plots: `results/confusion_matrix.png`

Device: **CPU** (`torch.cuda.is_available()` is False).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

All commands below assume the project root and an activated `.venv`.

Download CIFAR-10 and check tensors:

```powershell
python src/test_data.py
```

Train MobileNetV3-Small (CPU training is slow; 30 epochs at 224×224 can take many hours):

```powershell
python src/train.py
```

Smoke-test one epoch:

```powershell
python src/train.py --epochs 1
```

Evaluate, plot, and benchmark:

```powershell
python src/evaluate.py
python src/confusion_plot.py
python src/benchmark.py
python src/compare_models.py
```

Predict a single image:

```powershell
python src/predict.py path\to\image.jpg
```

Export and quantize after a checkpoint exists:

```powershell
python src/export_onnx.py
python src/quantize.py
```

Run the application:

```powershell
streamlit run app/app.py
```

Run tests:

```powershell
pytest
```

## Project structure

```text
Efficient-Edge-Vision/
├── app/
│   ├── app.py
│   └── camera.py
├── src/
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── benchmark.py
│   ├── predict.py
│   ├── quantize.py
│   └── export_onnx.py
├── models/
├── results/
├── notebooks/
├── tests/
├── docs/
├── README.md
├── requirements.txt
└── LICENSE
```

## Technologies

Python, PyTorch, Torchvision, OpenCV, NumPy, Matplotlib, scikit-learn, Streamlit, ONNX, ONNX Runtime

## License

MIT
