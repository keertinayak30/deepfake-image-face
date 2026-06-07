import io
import base64
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

model = tf.keras.models.load_model("best_model_fixed.keras", compile=False)
IMG_SIZE = 224

last_conv_layer = model.get_layer("resnet50").get_layer("conv5_block3_out")

resnet = model.layers[0]  # the ResNet50 base
head = model.layers[1:]   # pooling + dense layers

inp = tf.keras.Input(shape=(224, 224, 3))
conv_out = resnet(inp)         # ResNet output
final_out = inp                # will chain through head
x = conv_out
for layer in head:
    x = layer(x)

grad_model = tf.keras.models.Model(
    inputs=inp,
    outputs=[conv_out, x]
)

def prepare_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)  # shape: (224, 224, 3)
    return img_array

def compute_gradcam(img_array):
    input_tensor = preprocess_input(img_array.copy().astype(np.float32))
    input_tensor = np.expand_dims(input_tensor, axis=0) 

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), float(predictions[0][0])

def overlay_heatmap(img_array, heatmap):
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))

    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(
        np.uint8(img_array), 0.6,
        heatmap_colored, 0.4, 0
    )

    _, buffer = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    overlay_b64 = base64.b64encode(buffer).decode("utf-8")
    return overlay_b64

@app.get("/")
def root():
    return {"status": "Deepfake Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    img_array = prepare_image(image_bytes)

    heatmap, pred_score = compute_gradcam(img_array)

    label = "Real" if pred_score > 0.5 else "Fake"
    confidence = pred_score if pred_score > 0.5 else 1 - pred_score

    gradcam_b64 = overlay_heatmap(img_array, heatmap)

    return {
        "label": label,
        "confidence": round(float(confidence) * 100, 2),
        "gradcam_image": gradcam_b64
    }