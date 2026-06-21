import streamlit as st
import numpy as np
import cv2

from tensorflow.keras.models import load_model

# Load Model

model = load_model(
    r"D:\AIML\Deep Learning\Project\HandWritten Digit Recognizer\models\digit_cnn.keras"
)

st.title("Handwritten Digit Recognizer")

st.write(
    "Upload an image containing a handwritten digit."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_GRAYSCALE
    )

    st.image(
        img,
        caption="Uploaded Image"
    )

    img = cv2.resize(
        img,
        (28, 28)
    )

    img = 255 - img

    img = img / 255.0

    img = img.reshape(
        1,
        28,
        28,
        1
    )

    prediction = model.predict(img)

    digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    st.success(
        f"Predicted Digit: {digit}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )