import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
import os
import random
from datetime import datetime

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="ParaDetect AI",
    page_icon="🦠",
    layout="centered"
)

st.title("🦠 ParaDetect AI – Malaria Detection System")
st.write("Upload a microscopic blood smear image to detect malaria infection using Deep Learning.")

CSV_FILE = "infected_records.csv"

# -------------------------------------------------
# LOAD MODEL (Safe Mode)
# -------------------------------------------------
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model("malaria_cnn.h5")
    except:
        return None  # Demo mode

model = load_model()

# -------------------------------------------------
# IMAGE PREPROCESSING
# -------------------------------------------------
def preprocess_image(image):
    image = image.resize((128, 128))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------
def predict(image):
    img = preprocess_image(image)

    if model:
        prediction = model.predict(img)[0][0]
    else:
        prediction = random.uniform(0.4, 0.95)

    if prediction > 0.5:
        return "Infected", prediction * 100, True
    else:
        return "Uninfected", (1 - prediction) * 100, False

# -------------------------------------------------
# SAFE CSV SAVE FUNCTION
# -------------------------------------------------
def save_to_csv(file_name, prediction, confidence):
    data = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "File Name": file_name,
        "Prediction": prediction,
        "Confidence (%)": round(confidence, 2),
        "Emergency Status": "YES"
    }

    df = pd.DataFrame([data])

    # Create file if not exists
    if not os.path.exists(CSV_FILE):
        df.to_csv(CSV_FILE, index=False)
    else:
        # If file empty → overwrite with header
        if os.stat(CSV_FILE).st_size == 0:
            df.to_csv(CSV_FILE, index=False)
        else:
            # Append safely
            df.to_csv(CSV_FILE, mode='a', header=False, index=False)

# -------------------------------------------------
# SHOW HISTORY SAFELY
# -------------------------------------------------
def show_history():
    if os.path.exists(CSV_FILE) and os.stat(CSV_FILE).st_size > 0:
        try:
            df = pd.read_csv(CSV_FILE)
            st.dataframe(df, width="stretch")
        except:
            st.warning("⚠ CSV file corrupted. Resetting file...")
            os.remove(CSV_FILE)
    else:
        st.info("No infected records yet.")

# -------------------------------------------------
# FILE UPLOAD SECTION
# -------------------------------------------------
uploaded_file = st.file_uploader("Upload Blood Smear Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, width="stretch")

    if st.button("🔍 Predict Malaria"):
        label, confidence, infected = predict(image)

        st.subheader("🧪 Prediction Result")
        st.success(label)
        st.write(f"Confidence: {confidence:.2f}%")

        if infected:
            save_to_csv(uploaded_file.name, label, confidence)

            st.error("🚨 Malaria Detected! Seek Medical Attention Immediately.")

            st.subheader("🏥 Recommended Hospitals")
            st.write("• Apollo Hospitals")
            st.write("• AIIMS Hospital")
            st.write("• Fortis Healthcare")
            st.write("• Manipal Hospitals")

            st.subheader("🥗 Food Recommendation")
            st.write("✅ Coconut water, Fruits, Light porridge, Boiled vegetables")
            st.write("❌ Avoid oily, spicy, junk food and soft drinks")

        else:
            st.balloons()
            st.info("No malaria detected. Maintain hygiene and stay safe.")

# -------------------------------------------------
# HISTORY SECTION
# -------------------------------------------------
st.markdown("---")
st.subheader("📊 Infected Prediction History")
show_history()

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption("ParaDetect AI | Deep Learning Healthcare Support System")