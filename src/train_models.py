import json
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.features import MODELS_DIR, build_tfidf
from src.lstm_model import train_lstm
from src.preprocessing import load_csv, load_imdb


def evaluate(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n{'='*40}")
    print(f"{name}")
    print(f"{'='*40}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    return acc, cm


def save_model(model, filename):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved {filename}")


def main(csv_path=None):
    # --- Load data ---
    if csv_path:
        print("Loading CSV dataset...")
        df_train, df_test = load_csv(csv_path)
    else:
        print("Loading IMDB dataset...")
        df_train, df_test = load_imdb()

    print(f"Train samples: {len(df_train)}, Test samples: {len(df_test)}")

    # --- TF-IDF features ---
    print("\nBuilding TF-IDF features...")
    X_train, X_test, vectorizer = build_tfidf(
        df_train["text"], df_test["text"]
    )
    y_train = df_train["label"].values
    y_test = df_test["label"].values

    metrics = {}

    # --- Naive Bayes ---
    print("\nTraining Naive Bayes...")
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_acc, nb_cm = evaluate("Naive Bayes", y_test, nb.predict(X_test))
    save_model(nb, "naive_bayes.pkl")
    metrics["naive_bayes"] = {"accuracy": nb_acc, "confusion_matrix": nb_cm.tolist()}

    # --- Logistic Regression ---
    print("\nTraining Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, C=1.0)
    lr.fit(X_train, y_train)
    lr_acc, lr_cm = evaluate("Logistic Regression", y_test, lr.predict(X_test))
    save_model(lr, "logistic_regression.pkl")
    metrics["logistic_regression"] = {"accuracy": lr_acc, "confusion_matrix": lr_cm.tolist()}

    # --- LSTM ---
    print("\nTraining LSTM model...")
    _, _, lstm_metrics = train_lstm(df_train, df_test)
    metrics["lstm"] = lstm_metrics

    # --- Save metrics ---
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    print("\nAll models trained and saved to the models/ folder.")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    main(csv_path)
