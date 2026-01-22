import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("best_pest_model.h5")

class_names = [
    'ants', 'bees', 'beetle', 'caterpillar', 'earthworms',
    'earwig', 'grasshopper', 'moth', 'slug',
    'snail', 'wasp', 'weevil'
]

st.title("🌱 Agricultural Pest Classifier")
st.write("Upload an image of a pest to identify the species.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    confidence = np.max(predictions)
    predicted_class = class_names[np.argmax(predictions)]

    st.subheader(f"Prediction: **{predicted_class.upper()}**")
    st.write(f"Confidence: {confidence * 100:.2f}%")
