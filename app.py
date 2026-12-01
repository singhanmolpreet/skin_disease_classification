
import numpy as np
import cv2
import streamlit as st
from tensorflow.keras.models import load_model


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "ham10000_model.keras"
IMG_SIZE = 128

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

CLASS_FULL_NAMES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion"
}


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Skin Lesion Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)



# ============================================================
# 3. DARK THEME CSS
# ============================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #080b12;
    color: #f1f5f9;
}

/* Main content */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* General text */
.stApp p,
.stApp label,
.stApp li {
    color: #cbd5e1;
}

/* Header */
.hero {
    background: linear-gradient(135deg, #111827, #172554);
    padding: 2.5rem 1.5rem;
    border: 1px solid #263449;
    border-radius: 20px;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 8px 30px rgba(0,0,0,0.4);
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.5rem;
}

.hero-subtitle {
    font-size: 1rem;
    color: #a5b4fc;
}

/* Section headings */
.section-title {
    font-size: 1.3rem;
    font-weight: 750;
    color: #f8fafc;
    margin-top: 1.2rem;
    margin-bottom: 0.8rem;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: #111827;
    padding: 1rem;
    border: 1px solid #334155;
    border-radius: 15px;
}

[data-testid="stFileUploader"] section {
    background: #111827;
    border-color: #475569;
}

[data-testid="stFileUploader"] button {
    background: #1e293b;
    color: #ffffff;
    border: 1px solid #475569;
}

[data-testid="stFileUploader"] small {
    color: #94a3b8;
}

/* Result card */
.result-card {
    background: #111827;
    padding: 1.5rem;
    border-radius: 17px;
    border: 1px solid #263449;
    box-shadow: 0 5px 20px rgba(0,0,0,0.3);
    min-height: 270px;
}

.result-label {
    color: #94a3b8;
    font-size: 0.9rem;
    font-weight: 600;
}

.result-class {
    color: #f8fafc;
    font-size: 1.45rem;
    font-weight: 750;
    margin-top: 0.5rem;
    line-height: 1.4;
}

.class-code {
    color: #94a3b8;
    font-size: 0.9rem;
    margin-top: 0.5rem;
}

/* Confidence card */
.confidence-box {
    background: #172554;
    padding: 1rem;
    border-radius: 13px;
    border: 1px solid #1e40af;
    text-align: center;
    margin-top: 1rem;
}

.confidence-value {
    color: #60a5fa;
    font-size: 2.2rem;
    font-weight: 800;
}

.confidence-label {
    color: #bfdbfe;
    font-size: 0.85rem;
    font-weight: 600;
}

/* Top 3 prediction cards */
.prediction-card {
    background: #111827;
    padding: 1.2rem;
    min-height: 145px;
    height: 100%;
    border-radius: 15px;
    border: 1px solid #263449;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
}

.prediction-rank {
    color: #60a5fa;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 0.07em;
}

.prediction-name {
    color: #f8fafc;
    font-size: 1rem;
    font-weight: 750;
    line-height: 1.4;
    margin-top: 0.7rem;
}

.prediction-score {
    color: #94a3b8;
    font-size: 0.9rem;
    margin-top: 0.7rem;
}

/* Uploaded image */
[data-testid="stImage"] img {
    border-radius: 15px;
    border: 1px solid #334155;
}

/* Disclaimer */
.disclaimer {
    background: #2b1d0e;
    border: 1px solid #854d0e;
    border-radius: 14px;
    padding: 1.2rem;
    color: #fde68a;
    font-size: 0.9rem;
    line-height: 1.6;
    margin-top: 1.5rem;
}

.disclaimer b {
    color: #fbbf24;
}

/* Expander */
[data-testid="stExpander"] {
    background: #111827;
    border: 1px solid #263449;
    border-radius: 12px;
}

[data-testid="stExpander"] summary {
    color: #f1f5f9;
}

/* Chart area */
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
    background: #111827;
    border: 1px solid #263449;
    border-radius: 15px;
    padding: 1rem;
}

/* Progress bars */
.stProgress > div > div {
    background-color: #2563eb;
}

/* Buttons */
.stButton button {
    background: #1d4ed8;
    color: white;
    border: none;
    border-radius: 10px;
}

.stButton button:hover {
    background: #2563eb;
    color: white;
}

/* Info messages */
[data-testid="stAlert"] {
    background: #111827;
    color: #e2e8f0;
    border: 1px solid #334155;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 0.85rem;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid #263449;
}

/* Caption */
.stCaption {
    color: #94a3b8;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 4. LOAD CNN MODEL
# ============================================================

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


try:
    model = get_model()

except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess(image):

    # Resize image to model input dimensions
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Normalize pixel values between 0 and 1
    img = img / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0).astype("float32")

    return img


# ============================================================
# 6. HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">
        🔬 Skin Lesion Classification
    </div>
    <div class="hero-subtitle">
        CNN-Based Classification using the HAM10000 Dataset
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 7. INTRODUCTION AND UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">Upload a Skin Lesion Image</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a dermatoscopic image to obtain predictions "
    "across seven skin-lesion categories."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG"
)


# ============================================================
# 8. PREDICTION PROCESS
# ============================================================

if uploaded_file is not None:

    # Read uploaded image
    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        np.uint8
    )

    image_bgr = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    # Validate image
    if image_bgr is None:
        st.error("The uploaded file could not be read as an image.")
        st.stop()

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # IMAGE PREVIEW AND PREDICTION RESULT
    # --------------------------------------------------------

    image_col, result_col = st.columns(
        [1.05, 0.95],
        gap="large"
    )

    # Image preview
    with image_col:

        st.markdown(
            '<div class="section-title">Image Preview</div>',
            unsafe_allow_html=True
        )

        st.image(
            image_rgb,
            caption="Uploaded skin lesion image",
            width='stretch'
        )

        st.caption(
            f"File: {uploaded_file.name}"
        )

    # --------------------------------------------------------
    # RUN MODEL PREDICTION
    # --------------------------------------------------------

    img_input = preprocess(image_rgb)

    with st.spinner("Analyzing image..."):

        probs = model.predict(
            img_input,
            verbose=0
        )[0]

    # Validate model output
    if len(probs) != len(CLASS_NAMES):
        st.error("The model output does not match the seven expected classes.")
        st.stop()

    if not np.all(np.isfinite(probs)):
        st.error("The model returned invalid prediction values.")
        st.stop()

    # Sort predictions in descending order
    order = np.argsort(probs)[::-1]

    # Highest probability class
    top_class = CLASS_NAMES[order[0]]
    top_conf = float(probs[order[0]]) * 100

    # --------------------------------------------------------
    # MAIN RESULT CARD
    # --------------------------------------------------------

    with result_col:

        st.markdown(
            '<div class="section-title">Prediction Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""<div class="result-card">
<div class="result-label">Predicted Class</div>
<div class="result-class">{CLASS_FULL_NAMES[top_class]}</div>
<div class="class-code">Class code: <b>{top_class}</b></div>
<div class="confidence-box">
<div class="confidence-value">{top_conf:.1f}%</div>
<div class="confidence-label">Prediction Confidence</div>
</div>
</div>""",
            unsafe_allow_html=True
        )

    # ========================================================
    # 9. TOP THREE PREDICTIONS
    # ========================================================

    st.markdown(
        '<div class="section-title">Top 3 Predictions</div>',
        unsafe_allow_html=True
    )

    top3_cols = st.columns(3, gap="medium")

    for rank, idx in enumerate(order[:3], start=1):

        class_code = CLASS_NAMES[idx]
        class_name = CLASS_FULL_NAMES[class_code]
        confidence = float(probs[idx]) * 100

        with top3_cols[rank - 1]:

            st.markdown(
                f"""<div class="prediction-card">
<div class="prediction-rank">RANK {rank}</div>
<div class="prediction-name">{class_name}</div>
<div class="prediction-score">{class_code} &nbsp;•&nbsp; <b>{confidence:.1f}%</b></div>
</div>""",
                unsafe_allow_html=True
            )

    # ========================================================
    # 10. CONFIDENCE SCORE CHART
    # ========================================================

    st.markdown(
        '<div class="section-title">Confidence Scores for All Classes</div>',
        unsafe_allow_html=True
    )

    # Use short class codes for readable chart labels
    chart_data = {
        CLASS_NAMES[i]: float(probs[i])
        for i in range(len(CLASS_NAMES))
    }

    st.bar_chart(
        chart_data,
        y_label="Probability",
        x_label="Skin Lesion Class",
        height=350
    )

    # ========================================================
    # 11. DETAILED CLASS PROBABILITIES
    # ========================================================

    with st.expander("View Detailed Class Probabilities"):

        st.write(
            "The following values represent the model's "
            "output probabilities for each class."
        )

        for idx in order:

            class_code = CLASS_NAMES[idx]
            class_name = CLASS_FULL_NAMES[class_code]
            confidence = float(probs[idx]) * 100

            st.write(
                f"**{class_name} ({class_code})**"
            )

            st.progress(
                float(np.clip(probs[idx], 0, 1)),
                text=f"{confidence:.2f}%"
            )

    # ========================================================
    # 12. DISCLAIMER
    # ========================================================

    st.markdown("""
<div class="disclaimer">
<b>⚠️ Educational and Experimental Use Only</b><br><br>
This application is an educational and portfolio project
developed using a Convolutional Neural Network trained on
the HAM10000 dataset. It is <b>not a medical diagnostic tool</b>
and must not be used to diagnose skin conditions or make
treatment decisions. Please consult a qualified dermatologist
for any real skin concern.
</div>
""", unsafe_allow_html=True)


# ============================================================
# 13. EMPTY STATE
# ============================================================

else:

    st.info(
        "👆 Upload a skin lesion image above to begin classification."
    )

    st.markdown("""
    <div class="result-card">
        <div class="result-label">How it works</div>
        <div class="result-class">Three simple steps</div>
        <p>1. Upload a dermatoscopic image.</p>
        <p>2. The CNN processes the image and calculates class probabilities.</p>
        <p>3. View the predicted class, top-three alternatives and confidence chart.</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    <b>Skin Lesion Classification using CNN</b><br>
    HAM10000 Dataset &nbsp;•&nbsp; TensorFlow &nbsp;•&nbsp; OpenCV &nbsp;•&nbsp; Streamlit
</div>
""", unsafe_allow_html=True)
