import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def build_tfidf(train_texts, test_texts, max_features: int = 20000):
    """Fit a TF-IDF vectorizer on training texts and transform both splits."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    return X_train, X_test, vectorizer
