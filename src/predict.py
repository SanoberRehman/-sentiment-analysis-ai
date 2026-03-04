import os
import pickle
import sys

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessing import clean_text

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MAX_LEN = 200


def load_tfidf_model(name):
    with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(MODELS_DIR, name), "rb") as f:
        model = pickle.load(f)
    return vectorizer, model


def predict_sklearn(text: str, model_name: str) -> dict:
    """Predict sentiment using a sklearn model (NB or LR)."""
    vectorizer, model = load_tfidf_model(model_name)
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])

    prediction = model.predict(features)[0]
    probas = model.predict_proba(features)[0]

    return {
        "label": "Positive" if prediction == 1 else "Negative",
        "positive": float(probas[1]),
        "negative": float(probas[0]),
    }


def predict_lstm(text: str) -> dict:
    """Predict sentiment using the LSTM model."""
    model = load_model(os.path.join(MODELS_DIR, "lstm_model.keras"))
    with open(os.path.join(MODELS_DIR, "lstm_tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)

    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN)

    prob = float(model.predict(padded, verbose=0)[0][0])
    return {
        "label": "Positive" if prob > 0.5 else "Negative",
        "positive": prob,
        "negative": 1 - prob,
    }


def predict_all(text: str) -> dict:
    """Run all three models and return aggregated results."""
    nb = predict_sklearn(text, "naive_bayes.pkl")
    lr = predict_sklearn(text, "logistic_regression.pkl")
    lstm = predict_lstm(text)

    avg_pos = np.mean([nb["positive"], lr["positive"], lstm["positive"]])
    avg_neg = np.mean([nb["negative"], lr["negative"], lstm["negative"]])

    # Neutral = when models are close to undecided
    neutral = max(0, 1 - abs(avg_pos - avg_neg)) * 0.3

    total = avg_pos + avg_neg + neutral
    return {
        "positive": avg_pos / total * 100,
        "negative": avg_neg / total * 100,
        "neutral": neutral / total * 100,
        "models": {"naive_bayes": nb, "logistic_regression": lr, "lstm": lstm},
    }


def predict_batch(texts: list) -> "pd.DataFrame":
    """Run all 3 models on a list of texts and return a DataFrame."""
    import pandas as pd

    rows = []
    for text in texts:
        result = predict_all(text)
        models = result["models"]
        rows.append({
            "text": text,
            "overall_positive": round(result["positive"], 1),
            "overall_negative": round(result["negative"], 1),
            "overall_neutral": round(result["neutral"], 1),
            "nb_label": models["naive_bayes"]["label"],
            "lr_label": models["logistic_regression"]["label"],
            "lstm_label": models["lstm"]["label"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict \"Your text here\"")
        sys.exit(1)

    text = " ".join(sys.argv[1:])
    results = predict_all(text)

    print(f"\nInput: {text}")
    print(f"\nPositive: {results['positive']:.1f}%")
    print(f"Negative: {results['negative']:.1f}%")
    print(f"Neutral:  {results['neutral']:.1f}%")
    print("\nPer-model results:")
    for name, r in results["models"].items():
        print(f"  {name}: {r['label']} (pos={r['positive']:.3f}, neg={r['negative']:.3f})")
