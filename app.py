import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image

IMG_SIZE = 128
model = tf.keras.models.load_model("pneumonia_cnn.keras")
DISCLAIMER = ("**Disclaimer:** This application is for academic and research use only. "
              "It is not clinically validated and is not a medical diagnostic tool. "
              "Do not upload identifiable patient images.")

def preprocess(img):
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype="float32")[None, ..., None]

def classify(img):
    if img is None:
        raise gr.Error("Please upload a chest X-ray image (JPG, JPEG or PNG) first.")
    p = float(model.predict(preprocess(img), verbose=0)[0][0])
    return ("Pneumonia" if p >= 0.5 else "Normal"), {"Normal": 1 - p, "Pneumonia": p}

def reset():
    return None, "", None

with gr.Blocks(title="Pneumonia Classification using Customized CNN") as demo:
    gr.Markdown("# Pneumonia Classification from Chest X-rays\nA customized CNN classifies an uploaded X-ray as **Normal** or **Pneumonia**.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Upload X-ray (JPG / JPEG / PNG)", sources=["upload"], image_mode="RGB")
            with gr.Row():
                btn = gr.Button("Classify Image", variant="primary")
                clr = gr.Button("Reset / Clear")
        with gr.Column():
            out_label = gr.Textbox(label="Predicted category")
            out_probs = gr.Label(label="Class-wise probability scores", num_top_classes=2)
    gr.Markdown(DISCLAIMER)
    btn.click(classify, inp, [out_label, out_probs])
    clr.click(reset, None, [inp, out_label, out_probs])

if __name__ == "__main__":
    demo.launch()
