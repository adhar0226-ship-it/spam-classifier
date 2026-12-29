

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from preprocess import ensure_nltk_data, preprocess_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "email_spam.csv"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

# --- Dataset Schema Configuration (edit these if your CSV columns/labels change) ---
LABEL_COLUMN = "label"
TEXT_COLUMN = "text"
LABEL_MAPPING = {"ham": 0, "spam": 1}


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = None
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise RuntimeError(f"Could not decode {csv_path} with standard encodings.")

    missing = [col for col in (LABEL_COLUMN, TEXT_COLUMN) if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing expected column(s) {missing} in {csv_path.name}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df[[LABEL_COLUMN, TEXT_COLUMN]].rename(
        columns={LABEL_COLUMN: "label", TEXT_COLUMN: "message"}
    )
    df = df.dropna(subset=["label", "message"]).reset_index(drop=True)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["target"] = df["label"].map(LABEL_MAPPING)
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    return df


def evaluate_model(model, X_test_vec, y_test) -> dict:
    y_pred = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=200)
    labels = ["Not Spam (Ham)", "Spam"]
    annotations = np.array([
        [f"{cm[0, 0]}\n(True Ham)", f"{cm[0, 1]}\n(False Alarm)"],
        [f"{cm[1, 0]}\n(Missed Spam)", f"{cm[1, 1]}\n(Caught Spam)"],
    ])
    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1.5,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Label", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_model_comparison(results: dict, out_path: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    nb_vals = [results["Multinomial Naive Bayes"][m] * 100 for m in metrics]
    lr_vals = [results["Logistic Regression"][m] * 100 for m in metrics]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    bars1 = ax.bar(x - width / 2, nb_vals, width, label="Multinomial Naive Bayes", color="#3B82F6")
    bars2 = ax.bar(x + width / 2, lr_vals, width, label="Logistic Regression", color="#10B981")

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    min_score = min(nb_vals + lr_vals)
    ax.set_ylim(max(0, min(75, min_score - 5)), 103)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_top_spam_words(lr_model: LogisticRegression, vectorizer: TfidfVectorizer, out_path: Path) -> list:
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = lr_model.coef_[0]
    top_idx = np.argsort(coefs)[-12:]
    top_words = feature_names[top_idx]
    top_scores = coefs[top_idx]

    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=200)
    colors = plt.cm.Reds(np.linspace(0.45, 0.85, len(top_words)))
    ax.barh(top_words, top_scores, color=colors)
    ax.set_xlabel("Spam Signal Weight (Logistic Regression Coefficient)", fontsize=10, fontweight="bold")
    ax.set_title("Top 12 Words & Phrases Signaling Spam", fontsize=13, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return [{"word": w, "weight": round(float(s), 3)} for w, s in zip(reversed(top_words), reversed(top_scores))]


def export_models_for_web(vectorizer: TfidfVectorizer, models: dict, out_path: Path) -> None:
    """Export trained TF-IDF and classifier weights to JSON for static web hosting."""
    from nltk.corpus import stopwords

    ensure_nltk_data()
    vocab_items = sorted(vectorizer.vocabulary_.items(), key=lambda kv: kv[1])
    vocab = [term for term, _ in vocab_items]
    idf = [round(float(x), 6) for x in vectorizer.idf_]

    lr = models["Logistic Regression"]
    nb = models["Multinomial Naive Bayes"]

    payload = {
        "stopwords": sorted(stopwords.words("english")),
        "tfidf": {
            "ngram_range": list(vectorizer.ngram_range),
            "vocab": vocab,
            "idf": idf,
        },
        "models": {
            "Logistic Regression": {
                "type": "logistic_regression",
                "coef": [round(float(x), 6) for x in lr.coef_[0]],
                "intercept": round(float(lr.intercept_[0]), 6),
            },
            "Multinomial Naive Bayes": {
                "type": "multinomial_nb",
                "class_log_prior": [round(float(x), 6) for x in nb.class_log_prior_],
                "feature_log_prob": [
                    [round(float(x), 6) for x in nb.feature_log_prob_[0]],
                    [round(float(x), 6) for x in nb.feature_log_prob_[1]],
                ],
            },
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading dataset...")
    df = load_dataset(DATA_PATH)
    total_msgs = len(df)
    ham_count = int((df["target"] == 0).sum())
    spam_count = int((df["target"] == 1).sum())
    print(f"   Loaded {total_msgs} messages ({ham_count} Not Spam / Ham, {spam_count} Spam).")

    print("2. Preprocessing messages with NLTK...")
    df["clean_text"] = df["message"].apply(preprocess_text)

    print("3. Splitting into 80% train / 20% test (stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["target"],
        test_size=0.20,
        random_state=42,
        stratify=df["target"],
    )

    print("4. Vectorizing text with TF-IDF (unigrams + bigrams, max 3000 features)...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("5. Training models...")
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=2.0, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        metrics = evaluate_model(model, X_test_vec, y_test)
        results[name] = metrics
        print(
            f"   {name}: Accuracy={metrics['accuracy']*100:.2f}%, "
            f"Precision={metrics['precision']*100:.2f}%, "
            f"Recall={metrics['recall']*100:.2f}%, "
            f"F1={metrics['f1_score']*100:.2f}%"
        )

    # Pick the best model by F1-Score (best balance of catching spam & avoiding false alarms)
    best_model_name = max(results, key=lambda k: results[k]["f1_score"])
    best_model = models[best_model_name]
    print(f"\n6. Best model selected: {best_model_name} (F1={results[best_model_name]['f1_score']*100:.2f}%)")

    # Save artifacts
    joblib.dump(best_model, MODELS_DIR / "spam_model.joblib")
    joblib.dump(models, MODELS_DIR / "all_models.joblib")
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    export_models_for_web(vectorizer, models, MODELS_DIR / "model_export.json")

    # Generate plots
    best_cm = np.array(results[best_model_name]["confusion_matrix"])
    plot_confusion_matrix(best_cm, best_model_name, ASSETS_DIR / "confusion_matrix.png")
    plot_model_comparison(results, ASSETS_DIR / "model_comparison.png")
    top_spam_words = plot_top_spam_words(
        models["Logistic Regression"], vectorizer, ASSETS_DIR / "top_spam_words.png"
    )

    summary = {
        "dataset": {
            "file": "email_spam.csv",
            "total_messages": total_msgs,
            "ham_count": ham_count,
            "spam_count": spam_count,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "tfidf_features": int(len(vectorizer.get_feature_names_out())),
        },
        "best_model": best_model_name,
        "models": results,
        "top_spam_words": top_spam_words,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(MODELS_DIR / "model_export.json", "r", encoding="utf-8") as f:
        export_json_str = f.read()
    with open(MODELS_DIR / "model_bundle.js", "w", encoding="utf-8") as f:
        f.write(f"window.__METRICS_DATA__ = {json.dumps(summary)};\n")
        f.write(f"window.__MODEL_EXPORT__ = {export_json_str};\n")

    print("7. Saved models, metrics.json, model_bundle.js, and charts in models/ and assets/.")


if __name__ == "__main__":
    main()
