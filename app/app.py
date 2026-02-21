import gradio as gr
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("../model/pneumonia_model_87.keras")

IMG_SIZE = 224

def predict_xray(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    prediction = model.predict(img_array)[0][0]
    
    if prediction > 0.5:
        return {
            "Pneumonia": float(prediction),
            "Normal": float(1 - prediction)
        }
    else:
        return {
            "Normal": float(1 - prediction),
            "Pneumonia": float(prediction)
        }

interface = gr.Interface(
    fn=predict_xray,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Chest X-Ray Pneumonia Detection",
    description="Upload a chest X-ray image to detect Pneumonia using a deep learning model."
)

interface.launch()