import numpy as np
import cv2
import streamlit as st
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


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def preprocess(image):
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0).astype("float32")
    return img


st.set_page_config(page_title="HAM10000 Skin Lesion Classifier", layout="centered")
st.title("HAM10000 Skin Lesion Classifier")
st.caption(
    "CNN classifier trained on the HAM10000 dataset (7 classes). "
    "Educational/portfolio project — **not a medical diagnostic tool**."
)

model = get_model()

uploaded_file = st.file_uploader("Upload a skin lesion image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    st.image(image_rgb, caption="Uploaded image", use_column_width=True)

    img_input = preprocess(image_rgb)
    probs = model.predict(img_input, verbose=0)[0]
    order = np.argsort(probs)[::-1]

    top_class = CLASS_NAMES[order[0]]
    top_conf = probs[order[0]] * 100

    st.subheader(f"Predicted: {CLASS_FULL_NAMES[top_class]} ({top_class})")
    st.write(f"**Confidence: {top_conf:.1f}%**")

    st.markdown("**Top 3 predictions:**")
    for rank, idx in enumerate(order[:3], start=1):
        st.write(f"{rank}. {CLASS_FULL_NAMES[CLASS_NAMES[idx]]} ({CLASS_NAMES[idx]}) — {probs[idx]*100:.1f}%")

    st.markdown("**All class confidence scores:**")
    st.bar_chart({CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))})

    st.warning(
        "This is an educational/portfolio project, NOT a medical diagnostic tool. "
        "Consult a dermatologist for any real skin concern."
    )
