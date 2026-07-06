import os
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import nltk


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
PLOT_PATH = MODEL_DIR / "confusion_matrix.png"


def ensure_nltk_resources():
    """Download NLTK resources when available and fall back gracefully if not."""
    try:
        stopwords.words("english")
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            pass

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            pass


def preprocess_text(text):
    """Clean and normalize email text for model training."""
    if not isinstance(text, str):
        text = ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()

    try:
        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the", "to",
            "was", "were", "will", "with", "you", "your"
        }

    stemmer = PorterStemmer()
    cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
    return " ".join(cleaned_tokens)


def main():
    """Train the spam classifier and save the model artifacts."""
    ensure_nltk_resources()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, encoding="latin-1")

    # Keep the expected columns and rename them for consistency.
    if "message" not in df.columns:
        df = df.rename(columns={df.columns[1]: "message"})
    if "label" not in df.columns:
        df = df.rename(columns={df.columns[0]: "label"})

    df = df[["label", "message"]].copy()
    df.columns = ["label", "message"]

    # Remove duplicates and fill missing values.
    df = df.drop_duplicates().reset_index(drop=True)
    df["message"] = df["message"].fillna("")

    # Map labels to binary values.
    df["label"] = df["label"].str.strip().str.lower()
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label"])

    print("Preprocessing text...")
    df["message"] = df["message"].apply(preprocess_text)

    X = df["message"]
    y = df["label"]

    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    print("Evaluating model...")
    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 Score: {f1:.2%}")
    print("Confusion Matrix:")
    print(cm)

    # Save the trained model and vectorizer.
    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(model, model_file)

    with open(VECTORIZER_PATH, "wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    # Save a confusion matrix plot for documentation.
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()

    print(f"Artifacts saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
