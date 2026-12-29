
# preprocess.py

import re
from functools import lru_cache
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk_data() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


@lru_cache(maxsize=1)
def _get_nlp_tools():
    ensure_nltk_data()
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


def _clean_raw_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    #lower case text
    text = re.sub(r"<[^>]+>", " ", text)                 
    # rmv html tag
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   
    # rmv url
    text = re.sub(r"\S+@\S+", " ", text)                 
    # rmv email id
    text = re.sub(r"[^a-z\s]", " ", text)                
    # only one space
    text = re.sub(r"\s+", " ", text).strip()             
    # rmv more space
    return text


@lru_cache(maxsize=100000)
def _lemmatize_token(token: str) -> str:
    _, lemmatizer = _get_nlp_tools()
    return lemmatizer.lemmatize(token)


def preprocess_with_steps(text: str) -> dict:
    stop_words, _ = _get_nlp_tools()

    cleaned = _clean_raw_text(text)
    tokens = cleaned.split() if cleaned else []
    without_stopwords = [tok for tok in tokens if tok not in stop_words and len(tok) > 1]
    lemmatized = [_lemmatize_token(tok) for tok in without_stopwords]

    return {
        "original": text if isinstance(text, str) else "",
        "cleaned": cleaned,
        "tokens": tokens,
        "without_stopwords": without_stopwords,
        "lemmatized": lemmatized,
        "final_text": " ".join(lemmatized),
    }


def preprocess_text(text: str) -> str:
    return preprocess_with_steps(text)["final_text"]
