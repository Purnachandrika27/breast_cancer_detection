# Breast Cancer Prediction System

A web app that predicts whether a breast tumor is **benign** or **malignant** from 30 diagnostic measurements, using an Artificial Neural Network built with TensorFlow/Keras.

> For educational purposes only. Not medical advice or a diagnosis.

Live Demo: https://breastcancerdetection-purna.streamlit.app/

## How it works
- Input: 30 numeric tumor features (mean, standard error and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension).
- Preprocessing: min-max scaling to the 0-1 range. The scaler is fitted on the training data only (80% split, `random_state=101`).
- Model: a Keras ANN with 30 inputs, a 26-neuron ReLU layer, a 15-neuron ReLU layer (each followed by 0.5 dropout) and 1 sigmoid output, trained with early stopping.
- Output: Benign or Malignant, with the model's probability of malignancy (a probability above 0.5 is predicted as Malignant; labels are Malignant = 1, Benign = 0).
- Interface: Streamlit.

## Model performance

Evaluated on a validation/test split of 114 samples (20% split):

| Metric | Value |
|---|---|
| Evaluation accuracy | 98.25% (112 of 114) |
| Benign correctly identified | 71 of 72 |
| Malignant correctly identified | 41 of 42 |

**Limitation:** The same 114-sample split was also used as validation data for early stopping. Therefore, this evaluation is not an independent test, and the reported accuracy may be optimistic. This model is an educational demonstration and is not intended for medical diagnosis.

Dataset: Wisconsin Diagnostic Breast Cancer dataset (569 samples, 30 features).


## Run locally
```bash
git clone https://github.com/Purnachandrika27/breast_cancer_detection.git
cd breast_cancer_detection
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` - Streamlit app
- `Breast_Cancer_ANN_Notebook.ipynb` - notebook used to build, train and evaluate the model
- `1234ES_Drop_model.h5` - the trained Keras model
- `export_artifacts.py` - creates `BC_weights.npz` and `scaler_params.json` from the trained model
- `BC_weights.npz` - model weights loaded by the app
- `scaler_params.json` - feature min/max values used for scaling
- `requirements.txt` - dependencies

## Tech stack
Python, TensorFlow/Keras, scikit-learn, NumPy, Pandas, Streamlit
