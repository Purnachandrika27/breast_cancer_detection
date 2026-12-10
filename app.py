import json

import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Breast Cancer Prediction System")

# ---------------------------------------
# Load model weights and scaling ranges (cached)
# Both files are created from the trained model by export_artifacts.py
# ---------------------------------------

@st.cache_resource
def load_artifacts():
    # Same architecture as the trained model (1234ES_Drop_model.h5)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(30,)),
        tf.keras.layers.Dense(26, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(15, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    saved = np.load("BC_weights.npz")
    model.set_weights([saved["arr_%d" % i] for i in range(len(saved.files))])

    with open("scaler_params.json") as f:
        params = json.load(f)

    return model, np.array(params["data_min"]), np.array(params["data_max"])


model, feature_min, feature_max = load_artifacts()

# ---------------------------------------
# UI
# ---------------------------------------

st.title("Breast Cancer Prediction System")
st.write("Enter tumor measurements to predict cancer type")
st.caption("For educational purposes only. This is not medical advice or a diagnosis.")


def num_input(label, value):
    return st.number_input(label, value=float(value), format="%.4f")


# Order must match the training data: 10 mean, 10 SE, 10 worst features
values = [
    num_input("Radius Mean", 14.0),
    num_input("Texture Mean", 20.0),
    num_input("Perimeter Mean", 90.0),
    num_input("Area Mean", 600.0),
    num_input("Smoothness Mean", 0.1),
    num_input("Compactness Mean", 0.15),
    num_input("Concavity Mean", 0.2),
    num_input("Concave Points Mean", 0.1),
    num_input("Symmetry Mean", 0.2),
    num_input("Fractal Dimension Mean", 0.06),
    num_input("Radius SE", 0.2),
    num_input("Texture SE", 1.0),
    num_input("Perimeter SE", 1.5),
    num_input("Area SE", 20.0),
    num_input("Smoothness SE", 0.005),
    num_input("Compactness SE", 0.02),
    num_input("Concavity SE", 0.03),
    num_input("Concave Points SE", 0.01),
    num_input("Symmetry SE", 0.03),
    num_input("Fractal Dimension SE", 0.004),
    num_input("Radius Worst", 16.0),
    num_input("Texture Worst", 25.0),
    num_input("Perimeter Worst", 105.0),
    num_input("Area Worst", 800.0),
    num_input("Smoothness Worst", 0.12),
    num_input("Compactness Worst", 0.2),
    num_input("Concavity Worst", 0.3),
    num_input("Concave Points Worst", 0.15),
    num_input("Symmetry Worst", 0.25),
    num_input("Fractal Dimension Worst", 0.08),
]

# ---------------------------------------
# Prediction
# ---------------------------------------

if st.button("Predict"):
    x = np.array(values, dtype=float)
    x_scaled = ((x - feature_min) / (feature_max - feature_min)).reshape(1, -1)

    probability = float(model.predict(x_scaled, verbose=0)[0][0])

    if probability > 0.5:
        st.error(f"Model prediction: Malignant (model probability: {probability:.2%})")
    else:
        st.success(f"Model prediction: Benign (model probability of malignancy: {probability:.2%})")

    st.caption("Model probability is an output of a machine learning model, not a medical certainty. Consult a doctor for any diagnosis.")
