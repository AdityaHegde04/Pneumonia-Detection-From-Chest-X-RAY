# app_streamlit.py
import streamlit as st
from PIL import Image
import numpy as np
import os
import io
import time
import matplotlib.pyplot as plt

st.set_page_config(page_title="Pneumonia Detector", layout="centered")

st.title("Pneumonia Detection — Ensemble")
st.caption("Upload a chest X-ray (PNG / JPG). Uses your local ensemble models via predict_pneumonia_fixed.py")

# Option: force CPU (works only if predict module supports it via env var)
force_cpu = st.sidebar.checkbox("Force CPU (if you get GPU OOM)", value=False)
if force_cpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Import predict function (loads models once on first call)
try:
    from predict_pneumonia_fixed import predict_image
except Exception as e:
    st.error(f"Failed to import predict module: {e}")
    st.stop()

st.markdown("---")

uploaded = st.file_uploader("Choose an X-ray image", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a chest X-ray to get prediction. Example: `PNEUMONITIS 4.jpg`")
    st.stop()

# Preview image
try:
    image = Image.open(uploaded).convert("RGB")
except Exception as e:
    st.error(f"Cannot open image: {e}")
    st.stop()

st.image(image, caption="Uploaded X-ray", use_column_width=True)

# Save to temp path expected by predict_image
tmp_path = "tmp_upload.jpg"
with open(tmp_path, "wb") as f:
    f.write(uploaded.getvalue())

# Predict button to avoid immediate heavy model call on every small change
if st.button("Run prediction"):
    with st.spinner("Running ensemble prediction (models load once; first run is slower)..."):
        t0 = time.time()
        try:
            res = predict_image(tmp_path, threshold=0.5, verbose=False)
            dt = time.time() - t0
        except Exception as e:
            st.error(f"Prediction error: {e}")
            # show traceback if requested
            st.exception(e)
            st.stop()

    # Parse result
    prob = float(res.get("meta_prob", 0.0))
    inverted = float(res.get("meta_prob_inverted", 1.0 - prob))
    label = int(res.get("label", 0))
    name = res.get("label_name", "Pneumonia" if label == 1 else "Normal")

    st.success(f"Prediction done in {dt:.2f}s — **{name}**")
    st.write(f"Pneumonia probability: **{prob*100:.2f}%**")
    st.write(f"(Original model output interpreted as Normal probability: {inverted*100:.2f}%)")

    # Progress bar
    st.progress(min(max(prob, 0.0), 1.0))

    # Pie chart
    fig, ax = plt.subplots(figsize=(4, 3))
    vals = [prob, 1 - prob]
    labels = [f"Pneumonia {prob*100:.1f}%", f"Normal {(1-prob)*100:.1f}%"]
    ax.pie(vals, labels=labels, startangle=90, wedgeprops=dict(width=0.5))
    ax.set_aspect("equal")
    st.pyplot(fig)

    # Show stacked vector (debug) — collapsible
    if "stacked_vector" in res:
        with st.expander("Show stacked feature vector (debug)"):
            sv = np.array(res["stacked_vector"]).flatten()
            st.write(sv)

    # Option to save result to log file
    if st.button("Save result to log"):
        import json
        log = {
            "image_filename": getattr(uploaded, "name", tmp_path),
            "predicted_label": name,
            "pneumonia_prob": prob,
            "normal_prob": 1 - prob,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        os.makedirs("pred_logs", exist_ok=True)
        fname = os.path.join("pred_logs", f"pred_{int(time.time())}.json")
        with open(fname, "w") as f:
            json.dump(log, f, indent=2)
        st.success(f"Saved to {fname}")

# Extra: show recent predictions if any
if st.checkbox("Show recent prediction logs"):
    import glob, json
    files = sorted(glob.glob("pred_logs/*.json"), reverse=True)[:10]
    if not files:
        st.info("No logs found (click 'Save result to log' after a prediction).")
    else:
        for fn in files:
            with open(fn) as f:
                j = json.load(f)
            st.write(j)
