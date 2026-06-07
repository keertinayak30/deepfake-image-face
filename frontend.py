import streamlit as st
import requests
import base64
from PIL import Image
import io

st.set_page_config(
    page_title="Deepfake Face Detector",
    page_icon="🔍",
    layout="centered"
)

st.title("Deepfake Face Detector")
st.write("Upload a face image to check if it's real or AI-generated.")

uploaded_file = st.file_uploader(
    "Choose a face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    st.subheader("Uploaded Image")
    image = Image.open(uploaded_file)
    st.image(image, width=300)

    if st.button("Analyse Image"):

        with st.spinner("Analysing..."):

            uploaded_file.seek(0)

            response = requests.post(
                "http://127.0.0.1:8000/predict",
                files={"file": ("image.jpg", uploaded_file, "image/jpeg")}
            )

        if response.status_code == 200:
            result = response.json()

            label = result["label"]
            confidence = result["confidence"]
            gradcam_b64 = result["gradcam_image"]

            st.subheader("Result")
            if label == "Real":
                st.success(f"✅ {label} — {confidence}% confidence")
            else:
                st.error(f"🚨 {label} — {confidence}% confidence")

            st.subheader("Grad-CAM Explanation")
            st.write("Red regions = areas the model focused on most")
            gradcam_bytes = base64.b64decode(gradcam_b64)
            gradcam_image = Image.open(io.BytesIO(gradcam_bytes))
            st.image(gradcam_image, width=300)

        else:
            st.error(f"API error: {response.status_code}")