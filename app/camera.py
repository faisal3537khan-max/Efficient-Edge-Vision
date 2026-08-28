"""Camera capture helpers for Efficient Edge Vision."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
from PIL import Image

from predict import predict_image


def capture_webcam_frame(camera_index: int = 0):
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam.")

    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("Could not read a webcam frame.")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def predict_webcam(camera_index: int = 0):
    image = capture_webcam_frame(camera_index)
    result = predict_image(image)
    return image, result


if __name__ == "__main__":
    image, result = predict_webcam()
    print(f"Prediction: {result['label']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Inference: {result['latency_ms']:.2f} ms")
