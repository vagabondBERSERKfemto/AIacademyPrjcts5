import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

# загрузка модели
model = tf.keras.models.load_model("model.keras")

# загрузка классов
with open("classes.txt", "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]

st.set_page_config(page_title="Plant AI", page_icon="🌿")
st.title("🌿 Распознавание растений")
st.write("Загрузите фото растения — ИИ попробует его определить")

uploaded_file = st.file_uploader(
    "Загрузить изображение",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Загруженное изображение", use_container_width=True)

    # preprocessing
    img = image.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # предсказание
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    confidence = float(np.max(predictions))

    plant_name = class_names[class_index]

    st.markdown(f"### 🌱 Растение: **{plant_name}**")
    st.markdown(f"### 📊 Уверенность: **{confidence:.2%}**")
