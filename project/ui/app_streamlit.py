import time
from datetime import datetime
import streamlit as st
import pandas as pd
from PIL import Image

from torchvision import datasets
from src.predict import load_model, predict_image


# Config

MODEL_PATH = "outputs/models/pneumoscan_resnet18.pt"
DATA_DIR = "data/chest_xray"

HIGH_CONF = 0.80
LOW_CONF = 0.65

st.set_page_config(
    page_title="PneumoScan",
    page_icon="🫁",
    layout="centered"
)


# Load classes + model

@st.cache_data
def get_class_names():
    return datasets.ImageFolder(f"{DATA_DIR}/train").classes

@st.cache_resource
def get_model():
    classes = get_class_names()
    model, device = load_model(MODEL_PATH, classes)
    return model, device, classes

model, device, CLASS_NAMES = get_model()




def status(conf):
    if conf >= HIGH_CONF:
        return "High confidence"
    if conf >= LOW_CONF:
        return "Moderate confidence"
    return "Uncertain"


# Summary HTML 

def summary_html(ts, pred, conf, probs, class_order):
    rows = "".join(
        f"<tr><td>{cls}</td><td>{probs[cls]*100:.1f}%</td></tr>"
        for cls in class_order
    )

    return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>PneumoScan — Prediction Summary</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      background: #ffffff;
      padding: 28px;
      color: #111;
    }}
    .card {{
      border: 1px solid #e5e7eb;
      border-radius: 18px;
      padding: 26px;
      max-width: 900px;
      margin: auto;
    }}
    .title {{
      font-size: 36px;
      font-weight: 800;
    }}
    .subtitle {{
      margin-bottom: 20px;
      font-size: 18px;
      color: #374151;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 16px;
    }}
    th, td {{
      padding: 12px;
      border-bottom: 1px solid #e5e7eb;
      text-align: left;
    }}
    th {{
      background: #f9fafb;
    }}
    .footer {{
      margin-top: 20px;
      font-size: 13px;
      color: #6b7280;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="title">🫁 PneumoScan — Prediction Summary</div>
    <div class="subtitle">AI-assisted Pneumonia Detection</div>

    <p><strong>Timestamp:</strong> {ts}</p>
    <p><strong>Prediction:</strong> {pred}</p>
    <p><strong>Confidence:</strong> {conf*100:.1f}%</p>

    <h3>Class Probabilities</h3>
    <table>
      <tr><th>Class</th><th>Probability</th></tr>
      {rows}
    </table>

    <div class="footer">
      Academic / demo only. Not for clinical diagnosis.
    </div>
  </div>
</body>
</html>
"""




# Header

st.markdown("""
<div style='text-align:center; padding:10px 0 30px 0'>
  <h1 style='font-size:48px; margin-bottom:5px'>🫁 PneumoScan</h1>
  <p style='font-size:20px; color:#4b5563'>
    AI-powered Pneumonia Detection from Chest X-rays
  </p>
</div>
""", unsafe_allow_html=True)


# How it works

with st.expander("ℹ️ How PneumoScan Works"):
    st.markdown("""
    **1. Upload** a chest X-ray image  
    **2. Image preprocessing** (resize, normalization)  
    **3. CNN (ResNet-18)** performs classification  
    **4. Output:** Prediction + confidence + probabilities  

    Trained using the Kaggle Chest X-ray Pneumonia dataset.
    """)


# Model info

with st.expander("🧠 Model & Dataset Information"):
    st.markdown("""
    **Model:** ResNet-18 (Convolutional Neural Network)  
    **Framework:** PyTorch  
    **Dataset:** Kaggle Chest X-ray Pneumonia  
    **Classes:** Normal, Pneumonia  
    **Approach:** Supervised deep learning with transfer learning  
    """)


# Ethics & disclaimer

with st.expander("⚠️ Ethical Disclaimer"):
    st.markdown("""
    - This application is **for academic and demonstration purposes only**
    - It is **not a medical device**
    - Predictions should **never replace professional diagnosis**
    """)


# UPLOAD SECTION 

st.divider()
st.subheader("📤 Upload Chest X-ray")

uploaded = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded X-ray", use_container_width=True)

    if st.button("🔍 Analyze X-ray", type="primary"):
        with st.spinner("Analyzing image using deep learning..."):
            time.sleep(1)
            pred, conf, probs = predict_image(model, device, img, CLASS_NAMES)
            probs = dict(zip(CLASS_NAMES, probs))

       
        # Results
        
        st.subheader("🩺 Prediction Result")

        if pred == "NOT_XRAY":
            st.error("This does not look like a chest X-ray. Please upload a chest X-ray image.")
            st.stop()

        if pred.lower() == "pneumonia":
            st.error(f"Diagnosis: **{pred}**")
        else:
            st.success(f"Diagnosis: **{pred}**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{conf*100:.1f}%")
        c2.metric("Status", status(conf))
        c3.metric("Classes", len(CLASS_NAMES))

        st.progress(float(conf))

       
        # Probability chart
   
        st.subheader("📊 Prediction Breakdown")
        df = pd.DataFrame({
            "Class": probs.keys(),
            "Probability": probs.values()
        }).sort_values("Probability", ascending=False)

        st.bar_chart(df.set_index("Class"))

        st.caption(
            "Higher probability indicates stronger model confidence."
        )

        
        # Download report
        
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.download_button(
            "📄 Download Clinical Summary (HTML / PDF)",
            summary_html(ts, pred, conf, probs, CLASS_NAMES),
            "pneumoscan_summary.html",
            "text/html",
            help="Printable academic summary"
        )

st.caption("© PneumoScan- CS-351: by Wafa Abbas & Momina Najeeb")
