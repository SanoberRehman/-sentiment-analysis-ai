import re
import string

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Lowercase, strip URLs, punctuation, stopwords and tokenize."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS and t.isalpha()]
    return " ".join(tokens)


def load_imdb():
    """Load the IMDB dataset from Keras and return cleaned DataFrames."""
    from tensorflow.keras.datasets import imdb

    INDEX_FROM = 3
    (x_train, y_train), (x_test, y_test) = imdb.load_data(
        num_words=20000, index_from=INDEX_FROM
    )

    word_index = imdb.get_word_index()
    reverse_index = {v + INDEX_FROM: k for k, v in word_index.items()}
    reverse_index[0] = "<PAD>"
    reverse_index[1] = "<START>"
    reverse_index[2] = "<UNK>"

    def decode(sequence):
        return " ".join(reverse_index.get(i, "?") for i in sequence)

    train_texts = [decode(seq) for seq in x_train]
    test_texts = [decode(seq) for seq in x_test]

    df_train = pd.DataFrame({"text": train_texts, "label": y_train})
    df_test = pd.DataFrame({"text": test_texts, "label": y_test})

    df_train["text"] = df_train["text"].apply(clean_text)
    df_test["text"] = df_test["text"].apply(clean_text)

    return df_train, df_test


def load_csv(path: str, text_col: str = "text", label_col: str = "label"):
    """Load a CSV dataset and return cleaned train/test DataFrames."""
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(path)
    df = df[[text_col, label_col]].rename(
        columns={text_col: "text", label_col: "label"}
    )
    df["text"] = df["text"].astype(str).apply(clean_text)

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)
