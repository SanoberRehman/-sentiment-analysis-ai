import os

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, SpatialDropout1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

MAX_WORDS = 20000
MAX_LEN = 200
EMBED_DIM = 128


def build_lstm():
    model = Sequential([
        Embedding(MAX_WORDS, EMBED_DIM, input_length=MAX_LEN),
        SpatialDropout1D(0.3),
        LSTM(64, dropout=0.3, recurrent_dropout=0.3),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train_lstm(df_train, df_test, epochs=5, batch_size=64):
    tokenizer = Tokenizer(num_words=MAX_WORDS)
    tokenizer.fit_on_texts(df_train["text"])

    X_train = pad_sequences(tokenizer.texts_to_sequences(df_train["text"]), maxlen=MAX_LEN)
    X_test = pad_sequences(tokenizer.texts_to_sequences(df_test["text"]), maxlen=MAX_LEN)
    y_train = df_train["label"].values
    y_test = df_test["label"].values

    model = build_lstm()
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[EarlyStopping(patience=2, restore_best_weights=True)],
        verbose=1,
    )

    # Evaluate
    y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n{'='*40}")
    print("LSTM")
    print(f"{'='*40}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    # Save
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(os.path.join(MODELS_DIR, "lstm_model.keras"))

    import pickle
    with open(os.path.join(MODELS_DIR, "lstm_tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)

    print("Saved lstm_model.keras and lstm_tokenizer.pkl")
    return model, tokenizer, {"accuracy": acc, "confusion_matrix": cm.tolist()}
