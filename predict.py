# ==========================================================
# predict.py
# PART - 1
# ==========================================================

import os
import pickle
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pywt
import tensorflow as tf

from scipy.fft import fft
from scipy.fftpack import dct
from scipy.ndimage import convolve1d
from tensorflow.keras.models import load_model

tf.get_logger().setLevel("ERROR")

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "multi_cnn_model.keras")

FILES = {
    "imputer": os.path.join(BASE_DIR, "imputer.pkl"),
    "scaler": os.path.join(BASE_DIR, "scaler.pkl"),
    "variance": os.path.join(BASE_DIR, "variance_selector.pkl"),
    "kbest": os.path.join(BASE_DIR, "selectkbest.pkl"),
    "features": os.path.join(BASE_DIR, "multi_selected_features.npy"),
}

# ==========================================================
# CONSTANTS
# ==========================================================

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

CLASS_NAMES = {
    0: "No Heart Disease",
    1: "Heart Disease Level 1",
    2: "Heart Disease Level 2",
    3: "Heart Disease Level 3",
    4: "Heart Disease Level 4",
}

# ==========================================================
# LOAD MODEL & PREPROCESSORS
# ==========================================================

def _load():

    model = load_model(MODEL_PATH)

    with open(FILES["imputer"], "rb") as f:
        imputer = pickle.load(f)

    with open(FILES["scaler"], "rb") as f:
        scaler = pickle.load(f)

    with open(FILES["variance"], "rb") as f:
        variance = pickle.load(f)

    with open(FILES["kbest"], "rb") as f:
        kbest = pickle.load(f)

    selected = np.load(FILES["features"])

    return (
        model,
        imputer,
        scaler,
        variance,
        kbest,
        selected,
    )


(
    model,
    imputer,
    scaler,
    variance_selector,
    selectkbest,
    selected_features,
) = _load()

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

def fft_features(x):
    return np.abs(np.array([fft(r) for r in x]))


def dct_features(x):
    return np.array([dct(r, norm="ortho") for r in x])


def wavelet_features(x):
    return np.array([
        np.concatenate(pywt.dwt(r, "db1"))
        for r in x
    ])


def conv_features(x):
    kernel = np.array([-1, 0, 1])

    return np.array([
        convolve1d(r, kernel)
        for r in x
    ])


def create_sfv(x):

    return np.hstack([
        fft_features(x),
        dct_features(x),
        wavelet_features(x),
        conv_features(x),
    ])

# ==========================================================
# PREPROCESSING
# ==========================================================

def preprocess(values):

    df = pd.DataFrame([values], columns=FEATURES)

    x = imputer.transform(df)
    x = scaler.transform(x)

    sfv = create_sfv(x)

    sfv = variance_selector.transform(sfv)
    sfv = selectkbest.transform(sfv)
    sfv = sfv[:, selected_features]

    return sfv.reshape(1, sfv.shape[1], 1)

# ===================== END PART-1 =====================


# ==========================================================
# PREDICTION
# ==========================================================

def predict(values):
    """
    values = [
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]
    """

    if len(values) != len(FEATURES):
        raise ValueError(
            f"Expected {len(FEATURES)} inputs, got {len(values)}."
        )

    values = [float(v) for v in values]

    x = preprocess(values)

    prediction = model.predict(x, verbose=0)[0]

    predicted_class = int(np.argmax(prediction))

    confidence = round(
        float(prediction[predicted_class]) * 100,
        2,
    )

    probabilities = {
        CLASS_NAMES[i]: round(float(prob) * 100, 4)
        for i, prob in enumerate(prediction)
    }

    top2 = np.argsort(prediction)[::-1][:2]

    top2_predictions = [
        {
            "class_index": int(i),
            "disease": CLASS_NAMES[i],
            "confidence": round(float(prediction[i]) * 100, 2),
        }
        for i in top2
    ]

    return {
        "class_index": predicted_class,
        "disease": CLASS_NAMES[predicted_class],
        "confidence": confidence,
        "probabilities": probabilities,
        "top2": top2_predictions,
        "prediction_vector": prediction.tolist(),
    }


# ==========================================================
# OPTIONAL CONSOLE TEST
# ==========================================================

if __name__ == "__main__":

    sample = [
        56,     # age
        1,      # sex
        2,      # cp
        140,    # trestbps
        250,    # chol
        0,      # fbs
        1,      # restecg
        150,    # thalach
        0,      # exang
        1.2,    # oldpeak
        2,      # slope
        0,      # ca
        2       # thal
    ]

    result = predict(sample)

    print(result)

# ===================== END OF predict.py =====================