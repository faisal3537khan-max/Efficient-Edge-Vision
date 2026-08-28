# Efficient Edge Vision — Research Report

> Measured numbers in this report come from scripts on this machine. The MobileNetV3-Small checkpoint is the **30-epoch** run. The 90% accuracy target was met (95.96% test accuracy).

## 1. Abstract

This project investigates whether a lightweight convolutional architecture can classify CIFAR-10 images at a high accuracy target (approximately 90% or greater) while reducing model size and inference cost relative to a less optimized baseline. The work combines transfer learning, systematic benchmarking, quantization, and a small application for interactive inference.

## 2. Introduction

Edge devices cannot always host large vision models. Efficient Edge Vision treats accuracy and computational cost as joint objectives rather than training a classifier in isolation.

## 3. Problem statement

Image classifiers that reach competitive accuracy are often too large or too slow for resource-constrained deployment. The practical problem is to retain useful accuracy while shrinking parameters, disk footprint, and latency.

## 4. Research question

How can a computer vision model be optimized for edge deployment while maintaining high image classification accuracy and reducing computational requirements?

## 5. Objectives

- Establish a CIFAR-10 training and evaluation pipeline.
- Train a MobileNetV3-Small transfer-learning model as the efficient candidate.
- Train a small from-scratch CNN as a baseline.
- Measure accuracy, parameters, file size, latency, and FPS.
- Apply dynamic quantization and ONNX export after a reliable FP32 checkpoint exists.
- Report measured results without substituting placeholder numbers.

## 6. Background

MobileNetV3 is designed for mobile and edge inference using inverted residuals, depthwise separable convolutions, and squeeze-and-excitation. Transfer learning reuses ImageNet features and adapts the final classifier to ten CIFAR-10 classes.

## 7. Dataset

CIFAR-10 contains 60,000 32×32 RGB images across 10 classes, with a standard 50,000 / 10,000 train/test split. In this project, images are resized to 224×224 so pretrained MobileNetV3 features operate closer to their original scale.

## 8. Methodology

1. Load CIFAR-10 with train-time augmentation.
2. Replace the MobileNetV3-Small classifier with a 10-way linear head.
3. Fine-tune with AdamW, label smoothing, and cosine annealing.
4. Select the checkpoint with the best validation accuracy.
5. Evaluate with a classification report and confusion matrix.
6. Benchmark parameters, size, latency, and FPS on the local device.
7. Compare baseline CNN, FP32 MobileNetV3, and quantized MobileNetV3.

## 9. Baseline model

A compact three-block CNN trained from scratch. It is not expected to match MobileNetV3 accuracy; it exists so efficiency claims can be compared against a simple alternative.

## 10. Efficient model

MobileNetV3-Small with ImageNet initialization and a CIFAR-10 classification head.

## 11. Optimization techniques

- Transfer learning instead of training a large model from random weights
- Data augmentation (flip, crop, RandAugment at 224px)
- Dynamic INT8 quantization of Linear layers after the FP32 model is stable
- ONNX export for runtime-agnostic deployment experiments

## 12. Experimental setup

| Item | Value |
| --- | --- |
| Framework | PyTorch |
| Dataset | CIFAR-10 |
| Input size | 224×224 (configurable) |
| Primary model | MobileNetV3-Small |
| Optimizer | AdamW |
| Epoch budget | 30 (configurable) |
| Device | CPU on the current development machine (`torch.cuda.is_available()` was False) |

## 13. Results

| Model | Accuracy | Parameters | Size (MB) | Latency (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | not trained | 94,986 | — | 49.26 | 20.30 |
| MobileNetV3-Small FP32 | 95.96% (30 epochs) | 1,528,106 | 5.95 | 12.96 | 77.18 |
| MobileNetV3-Small INT8 | TBD | TBD | TBD | TBD | TBD |

Sources: `src/evaluate.py`, `src/confusion_plot.py`, `src/benchmark.py`. Baseline latency is architecture-only (random weights). MobileNet latency is from the dedicated 100-iteration benchmark on the trained checkpoint.

## 14. Accuracy analysis

On the 10,000-image CIFAR-10 test set, the 30-epoch MobileNetV3-Small model reached **95.96%** overall accuracy, above the 90% target. Per-class recall is strongest for automobile (98.5%), frog (98.1%), and ship (97.5%), and weakest for cat (91.1%) and dog (92.9%). The remaining errors are mostly cat↔dog (51 cats predicted as dogs, 50 dogs predicted as cats) and a smaller truck→automobile mix (28 trucks). Deer and truck, which were weak after one epoch, recovered to 96.8% and 96.0% recall.

## 15. Efficiency analysis

MobileNetV3-Small has 1.53 million parameters and a 5.95 MB FP32 checkpoint. On this CPU it averaged **12.96 ms** per 224×224 image (**77.18 FPS**) in the dedicated post-training benchmark. A smaller 95k-parameter baseline CNN was slower (49.26 ms) at the same input size, which shows that parameter count alone does not determine latency.

## 16. Accuracy-efficiency trade-off

After 30 epochs, MobileNetV3-Small sits at 95.96% accuracy, 5.95 MB, and 12.96 ms CPU latency. The accuracy half of the hypothesis is supported. The efficiency comparison versus a *trained* baseline CNN and versus INT8 quantization is still open.

## 17. Limitations

- The current machine is CPU-only, so training is slow and latency numbers will not represent a mobile NPU or CUDA GPU.
- Dynamic quantization in this first version targets Linear layers, not the full convolution stack.
- CIFAR-10 is a small, low-resolution academic dataset; results do not automatically transfer to unconstrained photographs or other datasets.
- Webcam photos are out-of-distribution relative to CIFAR-10, so live-camera accuracy can be substantially lower than the test-set score.

## 18. Future work

- Full INT8 static quantization with calibration
- Hardware measurements on a real edge board
- Larger or more realistic datasets
- Distillation from a stronger teacher
- TensorRT / OpenVINO / ONNX Runtime graph optimizations

## 19. Conclusion

The pipeline runs end to end. After 30 epochs, MobileNetV3-Small reached **95.96%** CIFAR-10 test accuracy at 5.95 MB and 12.96 ms CPU latency, meeting the 90% accuracy target. INT8 quantization and a trained baseline CNN remain future efficiency comparisons.

## 20. References

- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images.
- Howard, A., et al. (2019). Searching for MobileNetV3.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library.
- Wightman, R., et al. related MobileNet / ImageNet transfer-learning practice via torchvision model weights.
