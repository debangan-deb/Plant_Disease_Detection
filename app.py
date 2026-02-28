import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import json

st.set_page_config(page_title="Plant Disease Detection", layout="wide")

st.markdown("""
<style>
body {background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);}
.block-container {padding-top:2rem;}
h1 {text-align:center;color:white;font-size:42px;}
.card {background:#1c2b36;padding:25px;border-radius:15px;margin-bottom:25px;font-size:18px;}
.metric {background:#16222a;padding:20px;border-radius:12px;text-align:center;font-size:20px;}
.metric b {font-size:26px;}
.fade {animation:fadeIn 1.2s;}
@keyframes fadeIn {from{opacity:0;}to{opacity:1;}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_model.h5")

model = load_model()
class_names = json.load(open("class_names.json"))

def clean(x):
    return x.replace("___"," - ").replace("_"," ").title()

disease_info = {

"Apple - Apple Scab": {
"cause": "Fungal infection caused by Venturia inaequalis.",
"treatment": "Remove infected leaves and apply fungicide during early growth."
},

"Apple - Black Rot": {
"cause": "Caused by Botryosphaeria obtusa fungus.",
"treatment": "Prune infected areas and apply protective fungicide."
},

"Apple - Cedar Apple Rust": {
"cause": "Fungal disease caused by Gymnosporangium juniperi-virginianae.",
"treatment": "Remove nearby juniper plants and apply fungicide."
},

"Blueberry - Healthy": {},

"Cherry (Including Sour) - Powdery Mildew": {
"cause": "Fungal infection caused by Podosphaera species.",
"treatment": "Improve air circulation and apply sulfur-based fungicide."
},

"Cherry (Including Sour) - Healthy": {},

"Corn (Maize) - Cercospora Leaf Spot Gray Leaf Spot": {
"cause": "Fungal infection caused by Cercospora zeae-maydis.",
"treatment": "Use resistant hybrids and apply fungicide if severe."
},

"Corn (Maize) - Common Rust": {
"cause": "Caused by Puccinia sorghi fungus.",
"treatment": "Plant resistant varieties and monitor crop regularly."
},

"Corn (Maize) - Northern Leaf Blight": {
"cause": "Fungal disease caused by Exserohilum turcicum.",
"treatment": "Use resistant seeds and apply foliar fungicide."
},

"Grape - Black Rot": {
"cause": "Caused by Guignardia bidwellii fungus.",
"treatment": "Remove infected fruits and apply fungicide spray."
},

"Grape - Esca (Black Measles)": {
"cause": "Fungal disease affecting grapevine wood tissues.",
"treatment": "Prune infected vines and maintain vineyard hygiene."
},

"Grape - Leaf Blight (Isariopsis Leaf Spot)": {
"cause": "Caused by Pseudocercospora vitis fungus.",
"treatment": "Ensure good air circulation and apply fungicide."
},

"Orange - Haunglongbing (Citrus Greening)": {
"cause": "Bacterial infection spread by citrus psyllids.",
"treatment": "Remove infected trees and control insect vectors."
},

"Peach - Bacterial Spot": {
"cause": "Caused by Xanthomonas campestris bacteria.",
"treatment": "Use disease-free seeds and apply copper sprays."
},

"Pepper, Bell - Bacterial Spot": {
"cause": "Bacterial infection caused by Xanthomonas species.",
"treatment": "Avoid overhead irrigation and apply copper fungicide."
},

"Potato - Early Blight": {
"cause": "Fungal infection caused by Alternaria solani.",
"treatment": "Apply fungicide and practice crop rotation."
},

"Potato - Late Blight": {
"cause": "Caused by Phytophthora infestans pathogen.",
"treatment": "Use certified seeds and apply protective fungicide."
},

"Raspberry - Healthy": {},

"Soybean - Healthy": {},

"Squash - Powdery Mildew": {
"cause": "Fungal infection caused by Podosphaera xanthii.",
"treatment": "Improve sunlight exposure and apply sulfur spray."
},

"Strawberry - Leaf Scorch": {
"cause": "Fungal disease caused by Diplocarpon earlianum.",
"treatment": "Remove infected leaves and apply fungicide."
},

"Tomato - Bacterial Spot": {
"cause": "Bacterial infection caused by Xanthomonas species.",
"treatment": "Use resistant varieties and apply copper spray."
},

"Tomato - Early Blight": {
"cause": "Fungal infection by Alternaria solani.",
"treatment": "Remove infected leaves and apply fungicide."
},

"Tomato - Late Blight": {
"cause": "Caused by Phytophthora infestans.",
"treatment": "Avoid overhead watering and use fungicide spray."
},

"Tomato - Leaf Mold": {
"cause": "Fungal infection caused by Passalora fulva.",
"treatment": "Increase ventilation and apply fungicide."
},

"Tomato - Septoria Leaf Spot": {
"cause": "Caused by Septoria lycopersici fungus.",
"treatment": "Improve air flow and apply fungicide regularly."
},

"Tomato - Spider Mites Two-Spotted Spider Mite": {
"cause": "Infestation caused by spider mites.",
"treatment": "Use insecticidal soap and maintain plant humidity."
},

"Tomato - Target Spot": {
"cause": "Fungal disease caused by Corynespora cassiicola.",
"treatment": "Apply fungicide and remove infected debris."
},

"Tomato - Tomato Yellow Leaf Curl Virus": {
"cause": "Viral disease transmitted by whiteflies.",
"treatment": "Control whiteflies and remove infected plants."
},

"Tomato - Tomato Mosaic Virus": {
"cause": "Viral infection spread through contaminated tools.",
"treatment": "Disinfect tools and remove infected plants."
}
}
st.markdown("<h1>🌿 Plant Disease Detection</h1>", unsafe_allow_html=True)

st.markdown('<div class="card fade"><b>📌 Project Description</b><br>This system detects plant diseases using MobileNetV2 (Transfer Learning) trained on the PlantVillage dataset and provides basic advisory support.</div>', unsafe_allow_html=True)

c1,c2,c3 = st.columns(3)
c1.markdown('<div class="metric">📦<br><b>'+str(len(class_names))+'</b><br>Classes</div>', unsafe_allow_html=True)
c2.markdown('<div class="metric">🎯<br><b>95.6%</b><br>Validation Accuracy</div>', unsafe_allow_html=True)
c3.markdown('<div class="metric">🧠<br><b>MobileNetV2</b><br>Model</div>', unsafe_allow_html=True)

st.divider()

file = st.file_uploader("Upload leaf image", type=["jpg","png","jpeg"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)

    img = np.array(img.resize((224,224)))
    img = np.expand_dims(img,0)

    preds = model.predict(img)[0]
    top3 = np.argsort(preds)[-3:][::-1]

    label = clean(class_names[top3[0]])
    conf = preds[top3[0]]*100

    st.markdown(f'<div class="card fade"><b>🔍 Prediction</b><br><br><span style="color:#4CAF50;font-size:22px;"><b>{label} ({conf:.2f}%)</b></span></div>', unsafe_allow_html=True)

    if "Healthy" in label:
        st.success("The plant appears healthy. No treatment required.")
    else:
        st.warning("Disease detected.")

        if label in disease_info:
            st.markdown(f'<div class="card"><b>🧪 Cause</b><br>{disease_info[label]["cause"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card"><b>💊 Treatment</b><br>{disease_info[label]["treatment"]}</div>', unsafe_allow_html=True)
        else:
            st.info("Detailed cause and treatment information not available.")

    st.markdown("### 📊 Confidence Levels")
    for i in top3:
        st.progress(float(preds[i]))
        st.write(f"{clean(class_names[i])} — {preds[i]*100:.2f}%")