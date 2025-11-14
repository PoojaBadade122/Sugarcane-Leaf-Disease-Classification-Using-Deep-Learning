# # app.py
# # Streamlit app for sugarcane disease prediction
# # Run: streamlit run app.py

# import streamlit as st
# import tensorflow as tf
# import numpy as np
# from PIL import Image
# import json
# import pandas as pd

# # ----------------------------
# # Load model & classes
# # ----------------------------
# MODEL_PATH = "sugarcane_disease_model.keras"
# CLASS_PATH = "class.json"

# @st.cache_resource
# def load_model_and_classes():
#     model = tf.keras.models.load_model(MODEL_PATH)
#     with open(CLASS_PATH, "r") as f:
#         class_names = json.load(f)
#     return model, class_names

# model, class_names = load_model_and_classes()

# # Remedies (example)
# REMEDIES = {
#     "Healthy": "Maintain good practices.",
#     "Mosaic": "Use certified disease-free seed; control aphids.",
#     "RedRot": "Remove infected clumps; crop rotation; resistant varieties.",
#     "Rust": "Apply fungicide if severe; remove heavily infected leaves.",
#     "Yellow": "Check nitrogen levels; balanced fertilization.",
# }

# # ----------------------------
# # Prediction
# # ----------------------------
# def preprocess(img_pil):
#     img = img_pil.convert("RGB").resize((224,224))
#     arr = np.array(img).astype("float32")
#     arr = tf.keras.applications.resnet_v2.preprocess_input(arr)
#     return arr

# def predict_top3(img_pil):
#     arr = preprocess(img_pil)
#     preds = model.predict(arr[np.newaxis, ...], verbose=0)[0]
#     idx = np.argsort(preds)[-3:][::-1]
#     return [(class_names[i], float(preds[i])) for i in idx]

# # ----------------------------
# # Streamlit UI
# # ----------------------------
# st.set_page_config(page_title="Sugarcane Disease Detector 🌿")
# st.title("🌿 Sugarcane Leaf Disease Detector")
# st.write("Upload a clear photo of a leaf. Model will show top-3 predictions with confidence.")

# file = st.file_uploader("Upload leaf image", type=["jpg","jpeg","png","webp"])
# if file:
#     img = Image.open(file)
#     st.image(img, caption="Uploaded image", use_container_width=True)

#     top3 = predict_top3(img)

#     st.subheader("Predictions")
#     for lbl, prob in top3:
#         st.write(f"**{lbl}** — {prob:.2%}")
#         if lbl in REMEDIES:
#             st.caption("👉 " + REMEDIES[lbl])

#     # bar chart
#     labels, probs = zip(*top3)
#     df = pd.DataFrame({"Confidence": probs}, index=labels)
#     st.bar_chart(df)
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import pandas as pd
# 
MODEL_PATH = "artifacts/sugarcane_disease_model.keras"
CLASS_PATH = "artifacts/class.json"

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_model_and_classes()

REMEDIES = {
    "Healthy": "Maintain good practices.",
    "Mosaic": "Use certified disease-free seed; control aphids.",
    "RedRot": "Remove infected clumps; crop rotation; resistant varieties.",
    "Rust": "Apply fungicide if severe; remove heavily infected leaves.",
    "Yellow": "Check nitrogen levels; balanced fertilization.",
}

def preprocess(img_pil):
    img = img_pil.convert("RGB").resize((224,224))
    arr = np.array(img).astype("float32")
    arr = tf.keras.applications.resnet_v2.preprocess_input(arr)
    return arr

def predict_top3(img_pil):
    arr = preprocess(img_pil)
    preds = model.predict(arr[np.newaxis, ...], verbose=0)[0]
    idx = np.argsort(preds)[-3:][::-1]
    return [(class_names[i], float(preds[i])) for i in idx]

st.set_page_config(page_title="Sugarcane Disease Detector 🌿")
st.title("🌿 Sugarcane Leaf Disease Detector")
st.write("Upload a clear photo of a leaf. Model will show top-3 predictions with confidence.")

file = st.file_uploader("Upload leaf image", type=["jpg","jpeg","png","webp"])
if file:
    try:
        img = Image.open(file)
        st.image(img, caption="Uploaded image", use_container_width=True)

        top3 = predict_top3(img)

        st.subheader("Predictions")
        for lbl, prob in top3:
            st.write(f"**{lbl}** — {prob:.2%}")
            if lbl in REMEDIES:
                st.caption("👉 " + REMEDIES[lbl])

        labels, probs = zip(*top3)
        df = pd.DataFrame({"Confidence": probs}, index=labels)
        st.bar_chart(df)

    except Exception as e:
        st.error(f"Error processing image: {e}")


    