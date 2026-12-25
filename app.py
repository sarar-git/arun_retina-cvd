"""Demo: upload a fundus photo, see the probability and heatmaps.

    streamlit run app.py                     real model
    streamlit run app.py -- --config config.smoke.yaml
"""
import cv2
import numpy as np
import streamlit as st

from common import GROUPS, device, is_synthetic, load_config, parser
from dataset import to_tensor
from explain import explain_image, load_checkpoint, overlay
from preprocess import preprocess

cfg = load_config(parser(__doc__).parse_args())
st.set_page_config(page_title="Retinal hypertension demo", layout="wide")
st.title("Hypertension signs in retinal fundus images")
st.caption("Research prototype. It is not a medical device and does not diagnose heart disease.")
if is_synthetic(cfg):
    st.warning("This model was trained on synthetic images. Its predictions mean nothing.")

checkpoints = sorted((cfg["out_dir"] / "runs").glob("*/model.pt"), reverse=True)
if not checkpoints:
    st.error("No trained model yet. Run train.py or run_all.py first.")
    st.stop()


@st.cache_resource
def get_model(path):
    return load_checkpoint(path, cfg, device())


path = st.selectbox("Model", checkpoints, format_func=lambda p: p.parent.name)
model, saved = get_model(path)
st.write(GROUPS[saved["group"]])
upload = st.file_uploader("Fundus photograph", type=["jpg", "jpeg", "png"])
if upload:
    bgr = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("That file could not be read as an image.")
        st.stop()
    rgb = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
    x = to_tensor(rgb).unsqueeze(0).to(device())
    with st.spinner("Computing heatmaps"):
        prob, sign, cam, ig = explain_image(model, x, rgb, saved["threshold"], cfg["ig_steps"])
    left, right = st.columns(2)
    left.metric("Hypertension probability", f"{prob:.1%}")
    right.metric("Decision", "Hypertension signs" if sign > 0 else "Normal",
                 delta=f"cut-off {saved['threshold']:.0%}, set on validation data", delta_color="off")
    for col, img, name in zip(st.columns(3), (rgb, overlay(rgb, cam), overlay(rgb, ig)),
                              ("Processed image", "Grad-CAM", "Integrated Gradients")):
        col.image(img, caption=name, width="stretch")
    st.caption("Heatmaps show what influenced the predicted class, red most.")
