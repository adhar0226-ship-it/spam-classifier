# 🛡️ Spam Message Classifier

An end-to-end Natural Language Processing (NLP) web application that automatically classifies emails, SMS, or support-ticket messages as **Spam** or **Not Spam (Ham)**.

It supports **three ways to run**:
1. **GitHub Pages (Static Public Hosting)** — `index.html` loads the exported trained model weights (`models/model_export.json`) directly in the browser (no Render/Railway backend needed).
2. **HTML Frontend + Flask API** (`python api.py` serving `index.html`) — runs predictions through the Python backend API.
3. **Streamlit App** (`streamlit run app.py`) — interactive dashboard with single-message prediction, batch CSV classification, and performance charts.

---

## 📁 Project Structure

```text
spam classifier/
├── email_spam.csv                  # Labeled dataset (20,000 messages)
├── preprocess.py                   # NLTK text cleaning, tokenisation, stop-word removal & lemmatisation
├── train.py                        # Model training, evaluation & chart generation
├── app.py                          # Interactive Streamlit web application
├── api.py                          # Flask backend API serving index.html & ML model predictions
├── index.html                      # Frontend web UI connected to api.py
├── requirements.txt                # Python dependencies
├── .gitignore                      # Files excluded from Git
├── models/
│   ├── spam_model.joblib           # Best trained classifier (Logistic Regression)
│   ├── all_models.joblib           # Both trained models for comparison
│   ├── tfidf_vectorizer.joblib     # Fitted TF-IDF vectorizer (3,000 features)
│   ├── metrics.json                # Saved evaluation metrics & top spam words
│   └── model_export.json           # Exported TF-IDF & classifier weights for GitHub Pages
└── assets/
    ├── confusion_matrix.png        # Confusion matrix heatmap
    ├── model_comparison.png        # Logistic Regression vs Naive Bayes comparison
    └── top_spam_words.png          # Top 12 words signaling Spam
```

---

## 📊 Dataset Used

- **File:** `email_spam.csv` (columns: `label`, `text`)
- **Total Messages:** **20,000**
  - **Not Spam (Ham):** 10,628 (53.14%)
  - **Spam:** 9,372 (46.86%)
- **Train / Test Split:** 80% Training (16,000 messages) / 20% Testing (4,000 messages), stratified to preserve class balance.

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

Two classical NLP classifiers were trained and compared on the 4,000-message test set:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Selected)* | **95.80%** | **94.99%** | **96.10%** | **95.54%** |
| Multinomial Naive Bayes | 92.65% | 92.61% | 91.62% | 92.11% |

### Confusion Matrix (Logistic Regression on 4,000 Test Messages)
- **True Not Spam (Correctly allowed):** 2,031
- **False Alarm (Ham flagged as Spam):** 95
- **Missed Spam (Spam slipped through):** 73
- **Caught Spam (Correctly blocked):** 1,801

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
3. **Option A — Run the Streamlit App:**
   ```bash
   streamlit run app.py
   ```
4. **Option B — Run the HTML Frontend + Model API:**
   ```bash
   python api.py
   ```
   Then open `http://localhost:5000` in your browser.
