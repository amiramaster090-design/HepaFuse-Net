import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, models
from skimage.feature import graycomatrix, graycoprops

st.set_page_config(page_title="HepaFuse-Net Clinical AI", layout="wide")
CLASSES = ['HCC', 'Hemangioma', 'Liver_Fibrosis', 'Normal']
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

@st.cache_resource
def load_model():
    base_model = EfficientNetB0(weights=None, include_top=False, input_shape=(224, 224, 3))
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(4, activation='softmax')(x)
    model = models.Model(inputs=base_model.input, outputs=outputs)
    
    # تحميل الأوزان من ملف eff_weights.npz الموجود في GitHub
    data = np.load('eff_weights.npz', allow_pickle=True)
    weights = [data[k] for k in sorted(data.files, key=lambda x: int(x.split('_')[-1]))]
    model.set_weights(weights)
    return model

def generate_gradcam(model, img_array, pred_index):
    last_conv = model.get_layer('top_conv')
    grad_model = tf.keras.models.Model(model.inputs, [last_conv.output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        loss = preds[:, pred_index]
    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_out[0]), axis=-1).numpy()
    return np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-8)

st.title("HepaFuse-Net: Intelligent Liver Ultrasound Diagnosis")
st.write("Upload a liver ultrasound image to obtain multi-class diagnosis, Grad-CAM visual attention, Radiomics texture metrics, and Clinical Safety Gate decision.")

model = load_model()
uploaded_file = st.file_uploader("Upload Liver Ultrasound Image (PNG, JPG, BMP)", type=["png", "jpg", "jpeg", "bmp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (224, 224))
    enhanced = clahe.apply(resized)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    inp_tf = preprocess_input(np.expand_dims(rgb.astype(np.float32), axis=0))

    probs = model.predict(inp_tf, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]
    max_conf = float(probs[pred_idx]) * 100
    
    normal_prob = float(probs[3]) * 100
    pathology_prob = 100.0 - normal_prob

    try:
        hm = cv2.resize(generate_gradcam(model, inp_tf, pred_idx), (224, 224))
        hm_color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.6, hm_color, 0.4, 0)
    except Exception:
        overlay = rgb

    glcm = graycomatrix(resized, distances=[1, 3], angles=[0, np.pi/4], levels=256, symmetric=True, normed=True)
    contrast = float(np.mean(graycoprops(glcm, 'contrast')))
    homogeneity = float(np.mean(graycoprops(glcm, 'homogeneity')))
    energy = float(np.mean(graycoprops(glcm, 'energy')))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(rgb, caption="CLAHE Preprocessed Ultrasound", use_container_width=True)
    with col2:
        st.image(overlay, caption="Grad-CAM Visual Attention", use_container_width=True)
    with col3:
        if pred_label == 'Normal' and pathology_prob > normal_prob:
            st.subheader("Stage-1 Triage: Abnormality Detected")
            st.warning(f"Clinical Safety Gate: REFERRED TO RADIOLOGIST (Pathology Risk: {pathology_prob:.2f}% > Normal: {normal_prob:.2f}%)")
        else:
            st.subheader(f"Diagnosis: {pred_label}")
            if max_conf >= 75.0:
                st.success(f"Clinical Safety Gate: APPROVED ({max_conf:.2f}% >= 75%)")
            else:
                st.warning(f"Clinical Safety Gate: REFERRED TO RADIOLOGIST ({max_conf:.2f}% < 75%)")
        
        st.write("**Class Probabilities:**")
        for i, cls_name in enumerate(CLASSES):
            st.progress(float(probs[i]), text=f"{cls_name}: {probs[i]*100:.2f}%")
        st.write("**GLCM Radiomics Texture (Raw Parenchyma):**")
        st.text(f"Contrast: {contrast:.2f} | Homogeneity: {homogeneity:.4f} | Energy: {energy:.4f}")
