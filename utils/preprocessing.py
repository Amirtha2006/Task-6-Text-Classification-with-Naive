"""
preprocessing.py — Text preprocessing utilities for Naive Bayes text classification.
Handles: lowercase, punctuation removal, tokenization, stop word removal, stemming/lemmatization.
"""
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer


def setup_nltk():
    """Download required NLTK data files if not already present."""
    for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


def clean_text(text):
    """Lowercase, strip punctuation/special chars, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess(text, method='lemmatize'):
    """
    Full pipeline: clean → tokenize → remove stopwords → stem/lemmatize.
    Returns the final cleaned string.
    """
    setup_nltk()
    cleaned = clean_text(text)
    try:
        tokens = word_tokenize(cleaned)
    except Exception:
        tokens = cleaned.split()

    try:
        stops = set(stopwords.words('english'))
    except Exception:
        stops = set()

    filtered = [w for w in tokens if w not in stops and len(w) > 1]

    if method == 'stem':
        ps = PorterStemmer()
        result = [ps.stem(w) for w in filtered]
    elif method == 'lemmatize':
        lem = WordNetLemmatizer()
        result = [lem.lemmatize(w) for w in filtered]
    else:
        result = filtered

    return ' '.join(result)


def preprocess_steps(text, method='lemmatize'):
    """
    Same pipeline but returns a dict showing each intermediate step,
    useful for the Streamlit UI demonstration.
    """
    setup_nltk()
    original = text
    lowered = text.lower() if isinstance(text, str) else ""
    cleaned = clean_text(text)

    try:
        tokens = word_tokenize(cleaned)
    except Exception:
        tokens = cleaned.split()

    try:
        stops = set(stopwords.words('english'))
    except Exception:
        stops = set()

    filtered = [w for w in tokens if w not in stops and len(w) > 1]

    if method == 'stem':
        ps = PorterStemmer()
        final_tokens = [ps.stem(w) for w in filtered]
    elif method == 'lemmatize':
        lem = WordNetLemmatizer()
        final_tokens = [lem.lemmatize(w) for w in filtered]
    else:
        final_tokens = filtered

    return {
        'original': original,
        'lowercase': lowered,
        'cleaned': cleaned,
        'tokens': tokens,
        'no_stopwords': filtered,
        'final_tokens': final_tokens,
        'final_text': ' '.join(final_tokens),
    }
