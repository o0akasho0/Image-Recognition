import os
import urllib.request
from io import BytesIO
import numpy as np
import streamlit as st
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

MODEL_PATH = "mobilenetv2_imagenet.h5"

# Page configurations
st.set_page_config(
    page_title="AI Image Classifier",
    page_icon="🖼️",
    layout="centered"
)

# Custom premium CSS styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

/* Font family */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Header style styling */
.title-container {
    text-align: center;
    padding: 1.5rem 0;
}

.gradient-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #2A8CFF 0%, #70A6FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.sub-text {
    font-size: 1.05rem;
    color: #888888;
    max-width: 600px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Sample selection card */
.sample-box {
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    padding: 5px;
    text-align: center;
}

/* Prediction card list */
.prediction-card {
    background: rgba(42, 140, 255, 0.05);
    border: 1px solid rgba(42, 140, 255, 0.15);
    border-radius: 12px;
    padding: 1.2rem;
    margin-top: 1.5rem;
}

.prediction-title {
    font-size: 1.2rem;
    font-weight: 700;
    margin-bottom: 1rem;
    color: #2A8CFF;
}
</style>
""", unsafe_allow_html=True)

# Load model safely with fallback
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            st.sidebar.warning(f"Could not load local model `{MODEL_PATH}`. Falling back to online weights download...")
    
    # Download weights directly using Keras applications
    try:
        return tf.keras.applications.MobileNetV2(weights="imagenet")
    except Exception as e:
        st.error(f"Failed to initialize MobileNetV2 from Keras applications: {e}")
        return None

def predict_image(image, model):
    image = image.convert("RGB").resize((224, 224))
    image_array = tf.keras.utils.img_to_array(image)
    image_batch = np.expand_dims(image_array, axis=0)
    processed_image = preprocess_input(image_batch)

    predictions = model.predict(processed_image, verbose=0)
    decoded = decode_predictions(predictions, top=5)[0]
    return decoded

def safe_image(image, caption=None):
    try:
        st.image(image, caption=caption, use_container_width=True)
    except Exception:
        st.image(image, caption=caption, use_column_width=True)

def safe_button(label, key=None, type="secondary"):
    try:
        return st.button(label, key=key, type=type, use_container_width=True)
    except Exception:
        try:
            return st.button(label, key=key, type=type)
        except Exception:
            return st.button(label, key=key)

# Render title header
st.markdown("""
<div class="title-container">
    <h1 class="gradient-title">🖼️ AI Image Classifier</h1>
    <p class="sub-text">Upload a picture or select a sample image to classify using MobileNetV2. The model will identify objects with high speed and precision.</p>
</div>
""", unsafe_allow_html=True)

# Load model
with st.spinner("Initializing neural network..."):
    model = load_model()

if model is None:
    st.error("Error: Failed to load classification model. Check logs/network.")
    st.stop()

# Sample image dictionary
samples = {
    "Golden Retriever": "https://images.unsplash.com/photo-1552053831-71594a27632d?q=80&w=400&auto=format&fit=crop",
    "Sports Car": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?q=80&w=400&auto=format&fit=crop",
    "Coffee Cup": "https://images.unsplash.com/photo-1509042239860-f550ce710b93?q=80&w=400&auto=format&fit=crop"
}

# Image source selection
image_source = st.radio("Choose image source:", ["Upload your own", "Try a sample image"], horizontal=True)
selected_image = None

if image_source == "Try a sample image":
    st.write("Click one of the samples below to classify:")
    cols = st.columns(3)
    for idx, (name, url) in enumerate(samples.items()):
        with cols[idx]:
            safe_image(url, caption=name)
            if safe_button(f"Classify {name}", key=f"btn_{idx}"):
                with st.spinner(f"Downloading sample: {name}..."):
                    try:
                        req = urllib.request.Request(
                            url, 
                            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                        )
                        with urllib.request.urlopen(req) as response:
                            selected_image = Image.open(BytesIO(response.read()))
                    except Exception as e:
                        st.error(f"Error fetching sample image: {e}")
else:
    uploaded_file = st.file_uploader("Upload an image file", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file)

# Processing and Prediction
if selected_image is not None:
    col1, col2 = st.columns([1.1, 1])
    
    with col1:
        st.subheader("Selected Image")
        safe_image(selected_image)
        
    with col2:
        st.subheader("Classification")
        if safe_button("Identify Object", type="primary"):
            with st.spinner("Analyzing pixels..."):
                try:
                    results = predict_image(selected_image, model)
                    
                    st.markdown("""
                    <div class="prediction-card">
                        <div class="prediction-title">Top 5 Predictions</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    for _, label, probability in results:
                        formatted_label = label.replace("_", " ").title()
                        pct = probability * 100
                        
                        # Progress bar color logic
                        progress_val = min(float(probability), 1.0)
                        st.markdown(f"**{formatted_label}** — {pct:.2f}%")
                        st.progress(progress_val)
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
        else:
            st.info("Click 'Identify Object' to run neural network classification.")
else:
    st.info("Please upload an image or click a sample card above to begin.")

# Sidebar status
st.sidebar.title("🧠 Model Diagnostics")
st.sidebar.success("Model Status: Online & Ready")
st.sidebar.info(
    "📊 **MobileNetV2** is a lightweight, deep convolutional neural network trained on over 1.4 million images from the ImageNet database. "
    "It classifies images into 1,000 object categories with high accuracy and low latency."
)
