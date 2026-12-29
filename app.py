
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import preprocess_with_steps

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

st.set_page_config(
    page_title="Spam Message Classifier",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    """Load trained model, TF-IDF vectorizer, and evaluation metrics."""
    model = joblib.load(MODELS_DIR / "spam_model.joblib")
    all_models = joblib.load(MODELS_DIR / "all_models.joblib")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, all_models, vectorizer, metrics


def predict_message(text: str, model, vectorizer):
    """Preprocess text, vectorize with TF-IDF, and return prediction + probabilities."""
    steps = preprocess_with_steps(text)
    vec = vectorizer.transform([steps["final_text"]])
    pred = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0]
    ham_prob = float(probs[0])
    spam_prob = float(probs[1])
    return pred, ham_prob, spam_prob, steps


def main():
    st.title("🛡️ Spam Message Classifier")
    st.caption(
        "Automatically classifies SMS, email, or support-ticket text as **Spam** or **Not Spam (Ham)** "
        "using NLTK preprocessing, TF-IDF features, and Machine Learning."
    )

    if not (MODELS_DIR / "spam_model.joblib").exists():
        st.error("Model files not found! Please run `python train.py` first to train and save the model.")
        st.stop()

    default_model, all_models, vectorizer, metrics = load_artifacts()

    # Sidebar: choose model & view quick stats
    st.sidebar.header("⚙️ Settings & Info")
    model_names = list(all_models.keys())
    best_name = metrics["best_model"]
    selected_name = st.sidebar.selectbox(
        "Active Model",
        model_names,
        index=model_names.index(best_name),
        help="Compare Logistic Regression and Multinomial Naive Bayes.",
    )
    active_model = all_models[selected_name]
    m_stats = metrics["models"][selected_name]

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Active Model Metrics")
    st.sidebar.metric("Accuracy", f"{m_stats['accuracy'] * 100:.2f}%")
    st.sidebar.metric("Precision", f"{m_stats['precision'] * 100:.2f}%")
    st.sidebar.metric("Recall", f"{m_stats['recall'] * 100:.2f}%")
    st.sidebar.metric("F1-Score", f"{m_stats['f1_score'] * 100:.2f}%")

    tab1, tab2, tab3 = st.tabs(["🔍 Single Message", "📂 Batch CSV Upload", "📈 Model Performance"])

    # --- TAB 1: Single Message Prediction ---
    with tab1:
        st.subheader("Paste a message to classify")

        # Quick demo buttons
        col_ex1, col_ex2, col_ex3 = st.columns([1, 1, 2])
        if col_ex1.button("📩 Try Spam Example"):
            st.session_state["msg_input"] = (
                "CONGRATULATIONS! You have WON a FREE $1,000 gift card! "
                "Click http://claim-prize-now.com or call 0800-555-0199 immediately to claim your prize!"
            )
        if col_ex2.button("✅ Try Not Spam Example"):
            st.session_state["msg_input"] = (
                "Hey, are we still meeting for lunch at 1pm near the office? Let me know if you're running late."
            )

        user_text = st.text_area(
            "Enter SMS, email body, or support ticket text:",
            key="msg_input",
            height=140,
            placeholder="Type or paste a message here...",
        )

        if st.button("🚀 Predict", type="primary"):
            if not user_text.strip():
                st.warning("Please enter a message before clicking Predict.")
            else:
                pred, ham_prob, spam_prob, steps = predict_message(user_text, active_model, vectorizer)

                if pred == 1:
                    st.markdown(
                        f"""
                        <div style="background-color:#FEE2E2; border-left:6px solid #DC2626; padding:16px; border-radius:8px; margin-top:10px;">
                            <h3 style="color:#991B1B; margin:0;">🚨 SPAM DETECTED</h3>
                            <p style="color:#7F1D1D; margin:6px 0 0 0; font-size:16px;">
                                Confidence: <strong>{spam_prob * 100:.1f}%</strong> Spam
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(spam_prob)
                else:
                    st.markdown(
                        f"""
                        <div style="background-color:#DCFCE7; border-left:6px solid #16A34A; padding:16px; border-radius:8px; margin-top:10px;">
                            <h3 style="color:#166534; margin:0;">✅ NOT SPAM (Ham)</h3>
                            <p style="color:#14532D; margin:6px 0 0 0; font-size:16px;">
                                Confidence: <strong>{ham_prob * 100:.1f}%</strong> Not Spam
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(ham_prob)

                # Probability breakdown
                p_col1, p_col2 = st.columns(2)
                p_col1.metric("Not Spam (Ham) Probability", f"{ham_prob * 100:.1f}%")
                p_col2.metric("Spam Probability", f"{spam_prob * 100:.1f}%")

                # Live NLTK preprocessing breakdown
                with st.expander("🔬 See How NLTK Preprocessed This Message"):
                    st.write("**1. Lowercased & Cleaned (No URLs/Numbers/Symbols):**")
                    st.code(steps["cleaned"] or "(empty)")
                    st.write("**2. Tokens (Split into Words):**", steps["tokens"])
                    st.write("**3. After Stop-Word Removal:**", steps["without_stopwords"])
                    st.write("**4. After Lemmatisation (Root Words):**", steps["lemmatized"])

    # --- TAB 2: Batch CSV Upload ---
    with tab2:
        st.subheader("Classify Multiple Messages from a CSV File")
        st.write("Upload any `.csv` file and select the column containing the text messages.")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded, encoding="utf-8")
            except UnicodeDecodeError:
                uploaded.seek(0)
                batch_df = pd.read_csv(uploaded, encoding="latin-1")

            st.write(f"Loaded **{len(batch_df)}** rows.")
            text_col = st.selectbox("Select the message text column:", batch_df.columns)

            if st.button("Run Batch Classification"):
                preds = []
                spam_probs = []
                for msg in batch_df[text_col].astype(str):
                    pred, _, s_prob, _ = predict_message(msg, active_model, vectorizer)
                    preds.append("Spam" if pred == 1 else "Not Spam")
                    spam_probs.append(round(s_prob * 100, 1))

                result_df = batch_df.copy()
                result_df["Prediction"] = preds
                result_df["Spam_Confidence_%"] = spam_probs

                spam_total = sum(1 for p in preds if p == "Spam")
                st.success(f"Done! Found **{spam_total} Spam** and **{len(preds) - spam_total} Not Spam** messages.")
                st.dataframe(result_df.head(50), use_container_width=True)

                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Classified CSV",
                    data=csv_bytes,
                    file_name="classified_messages.csv",
                    mime="text/csv",
                )

    # --- TAB 3: Model Performance & Charts ---
    with tab3:
        st.subheader("Model Evaluation & Dataset Summary")
        ds = metrics["dataset"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Messages", ds["total_messages"])
        c2.metric("Not Spam (Ham)", ds["ham_count"])
        c3.metric("Spam Messages", ds["spam_count"])
        c4.metric("TF-IDF Features", ds["tfidf_features"])

        col_img1, col_img2 = st.columns(2)
        cm_path = ASSETS_DIR / "confusion_matrix.png"
        comp_path = ASSETS_DIR / "model_comparison.png"
        words_path = ASSETS_DIR / "top_spam_words.png"

        if cm_path.exists():
            col_img1.image(str(cm_path), caption="Confusion Matrix (Best Model)", use_container_width=True)
        if comp_path.exists():
            col_img2.image(str(comp_path), caption="Logistic Regression vs Multinomial Naive Bayes", use_container_width=True)
        if words_path.exists():
            st.image(str(words_path), caption="Top Words & Phrases Signaling Spam", use_container_width=True)


if __name__ == "__main__":
    main()
