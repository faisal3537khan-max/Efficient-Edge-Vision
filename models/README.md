Trained weight files are generated locally and are gitignored because they are large.

Create them from the project root:

```powershell
.\.venv\Scripts\activate
python src/train.py
```

Expected artifacts after training and export:

- `best_model.pth` — best MobileNetV3-Small checkpoint
- `baseline_cnn.pth` — optional baseline CNN (`python src/train.py --architecture baseline`)
- `best_model_int8.pth` — `python src/quantize.py`
- `best_model.onnx` — `python src/export_onnx.py`
