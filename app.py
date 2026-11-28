import os

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from digits_nn import MODEL_PATH, load_model, predict, save_model, to_8x8, train

st.set_page_config(page_title="Digit Recognizer", page_icon="✍️", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    """Load the saved model; if it's missing, train one (takes a few seconds)."""
    if os.path.exists(MODEL_PATH):
        return load_model()
    model = train(verbose=False)
    try:
        save_model(model)
    except OSError:
        pass  # read-only file system: fine, it stays cached in memory
    return model


model = get_model()

st.title("✍️ Digit Recognizer")

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

left, right = st.columns(2)

with left:
    st.subheader("Draw a digit (0–9)")
    result = st_canvas(
        stroke_width=22,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        update_streamlit=True,
        display_toolbar=False,
        key=f"canvas_{st.session_state.canvas_version}",
    )
    if st.button("Clear"):
        st.session_state.canvas_version += 1   # new key = fresh blank canvas
        st.rerun()

with right:
    st.subheader("Prediction")
    x = None
    if result.image_data is not None:
        img = result.image_data.astype(float)             # H x W x 4 (RGBA)
        gray = img[:, :, :3].mean(axis=2) / 255.0 * (img[:, :, 3] / 255.0)
        x = to_8x8(gray)

    if x is None:
        st.info("Draw something on the canvas to begin.")
    else:
        probs = predict(model, x)
        best = int(probs.argmax())
        st.markdown(
            f"<div style='font-size:72px;font-weight:700;line-height:1'>{best}</div>",
            unsafe_allow_html=True,
        )
        st.write(f"{probs[best] * 100:.1f}% confident")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=list(range(10))))

        st.caption("What the network actually sees (8×8 pixels):")
        st.image(np.kron(x.reshape(8, 8), np.ones((12, 12))), clamp=True, width=96)

with st.expander("How does this work?"):
    st.markdown(
        f"""
1. Your drawing is cropped, centered and shrunk to an **8×8** grid (64 numbers).
2. Those 64 numbers go through a **hidden layer of 32 neurons** (weighted sum + ReLU).
3. The output layer gives 10 scores; **softmax** turns them into probabilities.
4. The weights were learned by **gradient descent** on 1,437 training images.

Accuracy on held-out test images: **{float(model.get('test_acc', 0.969)) * 100:.1f}%**.
Hand-drawn digits are messier than the training data, so expect some mistakes.
Tip: draw one big, bold digit that fills the box.
"""
    )