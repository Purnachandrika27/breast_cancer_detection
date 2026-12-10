"""
Creates the two small files used by app.py from the trained model.

  BC_weights.npz      - weights of the trained model (1234ES_Drop_model.h5)
  scaler_params.json  - min/max values used for MinMax scaling

Scaling follows the training notebook: the dataset is split 80/20 with
random_state=101 and the MinMaxScaler is fitted on the training part only.
It also re-checks the test accuracy of the model with these artifacts.

Usage:  python export_artifacts.py
Needs:  numpy, h5py, scikit-learn
"""
import json

import h5py
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

MODEL_FILE = "1234ES_Drop_model.h5"

# Data: Malignant = 1, Benign = 0 (same encoding as the notebook)
data = load_breast_cancer()
y = (data.target == 0).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, y, test_size=0.2, random_state=101
)
scaler = MinMaxScaler().fit(X_train)

# Weights of the three Dense layers, in order
layers = ["dense_6", "dense_7", "dense_8"]
weights = []
with h5py.File(MODEL_FILE, "r") as f:
    for name in layers:
        group = f["model_weights"][name][name]
        weights += [group["kernel:0"][()], group["bias:0"][()]]

np.savez("BC_weights.npz", *weights)
with open("scaler_params.json", "w") as f:
    json.dump(
        {
            "feature_names": list(data.feature_names),
            "data_min": scaler.data_min_.tolist(),
            "data_max": scaler.data_max_.tolist(),
            "label_mapping": {"1": "Malignant", "0": "Benign"},
            "threshold": 0.5,
        },
        f,
        indent=2,
    )

# Re-check: predict the test set with the exported artifacts (dropout is off at inference)
W = weights
h = np.maximum(scaler.transform(X_test) @ W[0] + W[1], 0)
h = np.maximum(h @ W[2] + W[3], 0)
prob = 1 / (1 + np.exp(-(h @ W[4] + W[5]))).ravel()
accuracy = ((prob > 0.5).astype(int) == y_test).mean()
print("Saved BC_weights.npz and scaler_params.json")
print("Test accuracy: %.2f%% (%d samples)" % (accuracy * 100, len(y_test)))
