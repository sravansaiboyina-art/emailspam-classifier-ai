import os
import pickle
import re
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk


BASE_DIR = Path(__file__).resolve().parent
SPAM_TERMS = [
    "free", "winner", "claim", "prize", "click", "urgent", "bonus", "cash",
    "discount", "offer", "verify", "password", "account", "gift", "money",
    "bank", "now", "limited", "reward"
]
MODEL_PATH = BASE_DIR / "models" / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

app = Flask(__name__)


def ensure_nltk_resources():
    """Load NLTK resources used during text preprocessing."""
    try:
        stopwords.words("english")
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            pass


def preprocess_text(text):
    """Clean incoming email text the same way the training data was processed."""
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


def load_model_artifacts():
    """Load the trained model and vectorizer from disk."""
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    with open(VECTORIZER_PATH, "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    return model, vectorizer


ensure_nltk_resources()
model, vectorizer = load_model_artifacts()


@app.route("/", methods=["GET"])
def index():
    """Render the home page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Classify a submitted email as spam or ham."""
    payload = request.get_json(silent=True) or request.form
    message = (payload.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Please enter an email message before predicting."}), 400

    cleaned_message = preprocess_text(message)
    features = vectorizer.transform([cleaned_message])
    probabilities = model.predict_proba(features)[0]
    spam_probability = round(float(probabilities[1]) * 100, 2) if len(probabilities) > 1 else 0.0

    suspicious_terms = [term for term in SPAM_TERMS if re.search(rf"\b{re.escape(term)}\b", cleaned_message)]
    heuristic_boost = min(0.18, 0.03 * len(suspicious_terms))
    adjusted_spam_probability = min(0.99, max(0.01, (spam_probability / 100) + heuristic_boost))

    is_spam = adjusted_spam_probability >= 0.5
    label = "Spam" if is_spam else "Not Spam"
    confidence = round(max(adjusted_spam_probability, 1 - adjusted_spam_probability) * 100, 2)
    word_count = len(cleaned_message.split())

    if word_count < 5:
        insight = "This message is very short. Add more context for a more reliable result."
    elif suspicious_terms:
        insight = f"Suspicious terms detected: {', '.join(suspicious_terms[:4])}."
    else:
        insight = "No obvious spam keywords were detected in the text."

    summary = "This looks safe and is shown in green." if not is_spam else "This looks suspicious and is shown in red."

    return jsonify({
        "label": label,
        "confidence": confidence,
        "message": message,
        "is_spam": is_spam,
        "spam_probability": round(adjusted_spam_probability * 100, 2),
        "suspicious_terms": suspicious_terms,
        "word_count": word_count,
        "summary": summary,
        "insight": insight,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
