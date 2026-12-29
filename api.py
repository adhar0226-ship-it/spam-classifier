import json
import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from preprocess import ensure_nltk_data, preprocess_with_steps

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

app = Flask(__name__)
CORS(app)

# Ensure NLTK corpora/tokenizers are available on startup
ensure_nltk_data()

if not (MODELS_DIR / "spam_model.joblib").exists():
    raise FileNotFoundError(
        "Model files not found in models/. Run `python train.py` first."
    )

default_model = joblib.load(MODELS_DIR / "spam_model.joblib")
all_models = joblib.load(MODELS_DIR / "all_models.joblib")
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
    metrics_data = json.load(f)


@app.route("/")
def serve_index():
    """Serve the frontend index.html."""
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/assets/<path:filename>")
def serve_assets(filename: str):
    """Serve generated evaluation chart images."""
    return send_from_directory(ASSETS_DIR, filename)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "best_model": metrics_data.get("best_model"),
        "available_models": list(all_models.keys()),
    })


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    return jsonify({
        **metrics_data,
        "available_models": list(all_models.keys()),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    message = payload.get("message", "")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please provide a non-empty 'message' string."}), 400

    requested_model = payload.get("model")
    if requested_model and requested_model in all_models:
        model = all_models[requested_model]
        model_used = requested_model
    else:
        model = default_model
        model_used = metrics_data.get("best_model", "Default Model")

    steps = preprocess_with_steps(message)
    vec = vectorizer.transform([steps["final_text"]])
    pred = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0]
    ham_prob = float(probs[0])
    spam_prob = float(probs[1])
    is_spam = pred == 1

    return jsonify({
        "prediction": "Spam" if is_spam else "Not Spam",
        "is_spam": is_spam,
        "model_used": model_used,
        "ham_probability": round(ham_prob, 4),
        "spam_probability": round(spam_prob, 4),
        "confidence": round(spam_prob if is_spam else ham_prob, 4),
        "preprocessing": {
            "cleaned": steps["cleaned"],
            "tokens": steps["tokens"],
            "without_stopwords": steps["without_stopwords"],
            "lemmatized": steps["lemmatized"],
        },
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
