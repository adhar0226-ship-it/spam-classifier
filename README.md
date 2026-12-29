# 🛡️ Spam Message Classifier

An end-to-end Natural Language Processing (NLP) web application that automatically classifies emails, SMS, or support-ticket messages as **Spam** or **Not Spam (Ham)**.

It supports **two ways to run**:
1. **Direct Browser / GitHub Pages (No Server Needed)** — open `index.html` directly in your browser (or host it statically on GitHub Pages); it loads `models/model_bundle.js` and runs predictions in JavaScript with no backend server.
2. **Streamlit App** (`streamlit run app.py`) — interactive dashboard with single-message prediction, batch CSV classification, and performance charts.

---

## 📁 Project Structure

```text
spam classifier/
├── email_spam.csv                  # Labeled dataset (193,850 valid messages)
├── preprocess.py                   # NLTK text cleaning, tokenisation, stop-word removal & lemmatisation
├── train.py                        # Model training, evaluation & chart generation
├── app.py                          # Interactive Streamlit web application
├── index.html                      # Serverless frontend web UI (works via file:// or static hosting)
├── requirements.txt                # Python dependencies
├── .gitignore                      # Files excluded from Git
├── models/
│   ├── spam_model.joblib           # Best trained classifier (Logistic Regression)
│   ├── all_models.joblib           # Both trained models for comparison
│   ├── tfidf_vectorizer.joblib     # Fitted TF-IDF vectorizer (3,000 features)
│   ├── metrics.json                # Saved evaluation metrics & top spam words
│   ├── model_export.json           # Exported TF-IDF & classifier weights (JSON)
│   └── model_bundle.js             # Bundled metrics + model weights for serverless file:// & static hosting
└── assets/
    ├── confusion_matrix.png        # Confusion matrix heatmap
    ├── model_comparison.png        # Logistic Regression vs Naive Bayes comparison
    └── top_spam_words.png          # Top 12 words signaling Spam
```

---

## 📊 Dataset Used

- **File:** `email_spam.csv` (columns: `label`, `text`)
- **Total Messages:** **193,850**
  - **Not Spam (Ham):** 102,159 (52.70%)
  - **Spam:** 91,691 (47.30%)
- **Train / Test Split:** 80% Training (155,080 messages) / 20% Testing (38,770 messages), stratified to preserve class balance.

---

## 🧹 Preprocessing Pipeline (`preprocess.py`)

Every message goes through a 6-step NLTK cleaning pipeline before reaching the model:
1. **Lowercasing:** Converts all text to lowercase (`FREE` → `free`).
2. **Noise Removal:** Strips HTML tags, URLs (`http://...`, `www....`), email addresses, numbers, and punctuation.
3. **Tokenisation:** Splits sentences into individual words using `nltk.tokenize.word_tokenize`.
4. **Stop-Word Removal:** Drops common English filler words (`the`, `is`, `at`, `and`) using `nltk.corpus.stopwords`.
5. **Lemmatisation:** Reduces words to their dictionary root form (`winning` → `win`, `prizes` → `prize`) using `WordNetLemmatizer`.
6. **TF-IDF Vectorisation:** Converts cleaned text into numerical importance scores (`TfidfVectorizer` with `max_features=3000` and unigrams + bigrams `ngram_range=(1, 2)`).

---

## 🤖 Model Choice & Evaluation Results

Two classical NLP classifiers were trained and compared on the 38,770-message test set:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | **96.76%** | **96.01%** | **97.20%** | **96.60%** |
| Multinomial Naive Bayes | 92.46% | 93.26% | 90.59% | 91.91% |

### Confusion Matrix (Logistic Regression on 38,770 Test Messages)
- **True Not Spam (Correctly allowed):** 19,691
- **False Alarm (Ham flagged as Spam):** 741
- **Missed Spam (Spam slipped through):** 514
- **Caught Spam (Correctly blocked):** 17,824

![Confusion Matrix](assets/confusion_matrix.png)

---

## 🚀 How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the model (optional — pre-trained artifacts are already in `models/`):**
   ```bash
   python train.py
   ```
3. **Option A — Open the Serverless Web UI directly:**
   Double-click `index.html` (or open it in any browser) — no server required.
4. **Option B — Run the Streamlit App:**
   ```bash
   streamlit run app.py
   ```
