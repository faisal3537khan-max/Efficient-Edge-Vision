from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import time

import streamlit as st
import torch
from PIL import Image

from config import BEST_MODEL_PATH, CLASS_NAMES, DEVICE, IMAGE_SIZE, RESULTS_DIR
from data import get_inference_transform
from model import create_model


st.set_page_config(
    page_title="Efficient Edge Vision",
    page_icon="👁️",
    layout="centered",
)


@st.cache_resource
def load_model():
    if not BEST_MODEL_PATH.exists():
        return None

    model = create_model()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def predict(model, image: Image.Image):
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
    scores = {
        CLASS_NAMES[i]: float(probabilities[0, i] * 100)
        for i in range(len(CLASS_NAMES))
    }
    return label, confidence.item() * 100, latency_ms, scores


def render_result(label, confidence, latency_ms, scores):
    st.success(f"Prediction: {label.upper()}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Confidence", f"{confidence:.2f}%")
    col2.metric("Inference Time", f"{latency_ms:.2f} ms")
    col3.metric("Approx. FPS", f"{1000.0 / latency_ms:.1f}" if latency_ms else "n/a")
    st.bar_chart(scores, horizontal=True)


def main():
    st.title("👁️ Efficient Edge Vision")
    st.write("Lightweight CIFAR-10 image classification for edge-style inference.")
    st.caption(f"Device: `{DEVICE}` · Input size: `{IMAGE_SIZE}×{IMAGE_SIZE}`")

    model = load_model()
    if model is None:
        st.warning(
            "No trained model found yet. Train one from the project root:\n\n"
            "`python src/train.py`"
        )
        st.stop()

    tab_upload, tab_camera = st.tabs(["Upload image", "Camera"])

    with tab_upload:
        sample_paths = sorted(RESULTS_DIR.glob("sample_*.png"))
        if sample_paths:
            sample_names = ["(none)"] + [path.name for path in sample_paths]
            selected = st.selectbox("Or try a CIFAR-10 sample", sample_names)
        else:
            selected = "(none)"

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
        )

        image = None
        caption = "Input image"
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            caption = "Uploaded image"
        elif selected != "(none)":
            image = Image.open(RESULTS_DIR / selected).convert("RGB")
            caption = selected

        if image is not None:
            st.image(image, caption=caption, width="stretch")
            label, confidence, latency_ms, scores = predict(model, image)
            render_result(label, confidence, latency_ms, scores)

    with tab_camera:
        camera_image = st.camera_input("Capture a frame")
        if camera_image:
            image = Image.open(camera_image).convert("RGB")
            label, confidence, latency_ms, scores = predict(model, image)
            render_result(label, confidence, latency_ms, scores)


if __name__ == "__main__":
    main()
