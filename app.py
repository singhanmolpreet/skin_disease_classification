import numpy as np
import cv2
import gradio as gr
from tensorflow.keras.models import load_model

MODEL_PATH = "ham10000_model.keras"
IMG_SIZE = 128

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

CLASS_FULL_NAMES = {
    'akiec': 'Actinic keratoses / intraepithelial carcinoma',
    'bcc': 'Basal cell carcinoma',
    'bkl': 'Benign keratosis-like lesion',
    'df': 'Dermatofibroma',
    'mel': 'Melanoma',
    'nv': 'Melanocytic nevus',
    'vasc': 'Vascular lesion',
}

model = load_model(MODEL_PATH)


def preprocess(image):
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0).astype("float32")
    return img


def predict(image):
    if image is None:
        return {}, "Please upload an image."

    img = preprocess(image)
    probs = model.predict(img, verbose=0)[0]

    order = np.argsort(probs)[::-1]
    top_class = CLASS_NAMES[order[0]]
    top_conf = probs[order[0]] * 100

    label_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    top3_lines = []
    for rank, idx in enumerate(order[:3], start=1):
        top3_lines.append(
            f"{rank}. {CLASS_FULL_NAMES[CLASS_NAMES[idx]]} ({CLASS_NAMES[idx]}) — {probs[idx]*100:.1f}%"
        )

    report = (
        f"### Predicted: {CLASS_FULL_NAMES[top_class]} ({top_class})\n"
        f"**Confidence: {top_conf:.1f}%**\n\n"
        f"**Top 3 predictions:**\n" + "\n".join(top3_lines) + "\n\n"
        f"---\n"
        f"⚠️ This is an educational/portfolio project, NOT a medical diagnostic tool. "
        f"Consult a dermatologist for any real skin concern."
    )

    return label_dict, report


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload a skin lesion image"),
    outputs=[
        gr.Label(num_top_classes=7, label="Confidence Scores"),
        gr.Markdown(label="Report"),
    ],
    title="HAM10000 Skin Lesion Classifier",
    description=(
        "CNN classifier trained on the HAM10000 dataset (7 classes). "
        "Upload a dermatoscopic-style image to get predicted class and confidence scores. "
        "**Not for real medical use.**"
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
