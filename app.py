"""
app.py — Text Classification with Naive Bayes
Main Streamlit application.  Run with:  streamlit run app.py
"""

import os, pickle, io
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from utils.preprocessing import preprocess, preprocess_steps, setup_nltk
from utils.visualization import (plot_class_distribution, plot_top_words,
                                 plot_wordcloud, plot_confusion_matrix,
                                 plot_metrics_bar)

# ────────────────────────────────────────────
# Page config
# ────────────────────────────────────────────
st.set_page_config(page_title="Text Classification — Naive Bayes", page_icon="📩", layout="wide")
setup_nltk()
os.makedirs("models", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

# ────────────────────────────────────────────
# Session state defaults
# ────────────────────────────────────────────
DEFAULTS = dict(df=None, pipeline=None, metrics={}, class_report="",
                params={}, cm=None, history=[], text_col="message", label_col="label")
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ────────────────────────────────────────────
# Helper: load default dataset
# ────────────────────────────────────────────
def load_default():
    path = "dataset/spam.csv"
    if not os.path.exists(path):
        st.info("Downloading SMS Spam dataset …")
        try:
            from download_dataset import download_and_extract_spam_dataset
            download_and_extract_spam_dataset()
        except Exception as e:
            st.error(f"Download failed: {e}")
            return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Cannot read dataset: {e}")
        return None

# Load once
if st.session_state.df is None:
    st.session_state.df = load_default()

# Try loading saved model
if st.session_state.pipeline is None and os.path.exists("models/trained_model.pkl"):
    try:
        with open("models/trained_model.pkl", "rb") as f:
            saved = pickle.load(f)
        st.session_state.pipeline = saved["pipeline"]
        st.session_state.metrics = saved["metrics"]
        st.session_state.class_report = saved["class_report"]
        st.session_state.params = saved["params"]
        st.session_state.cm = saved["cm"]
    except Exception:
        pass

# ────────────────────────────────────────────
# Sidebar
# ────────────────────────────────────────────
st.sidebar.title("📩 Naive Bayes Classifier")
st.sidebar.caption("Text Classification App · v1.0")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "🏠 Dashboard",
    "📂 Dataset Overview",
    "🔧 Text Preprocessing",
    "📊 Data Exploration",
    "🏋️ Model Training",
    "🎯 Prediction",
    "📈 Evaluation",
    "📚 About / Documentation",
])

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Model Settings")
vec_choice = st.sidebar.selectbox("Vectorizer", ["TF-IDF", "Count Vectorizer"])
nb_choice  = st.sidebar.selectbox("Classifier", ["Multinomial NB", "Bernoulli NB"])
alpha_val  = st.sidebar.slider("Smoothing (α)", 0.01, 10.0, 1.0, 0.1)

# ────────────────────────────────────────────
# PAGE 1 — Dashboard
# ────────────────────────────────────────────
if page == "🏠 Dashboard":
    st.title("📩 Text Classification with Naive Bayes")
    st.markdown("---")
    st.markdown("""
    Welcome to the **Text Classification** app!  This interactive tool demonstrates the
    complete machine learning workflow:
    
    1. **Load & explore** a text dataset  
    2. **Preprocess** raw text (clean → tokenize → remove stop words → lemmatize)  
    3. **Visualize** class distributions and word patterns  
    4. **Train** a Naive Bayes model with your choice of vectorizer  
    5. **Predict** custom text inputs in real time  
    6. **Evaluate** model accuracy, precision, recall, F1, and confusion matrix  
    """)

    c1, c2, c3, c4 = st.columns(4)
    df = st.session_state.df
    c1.metric("Total Records", f"{len(df):,}" if df is not None else "0")
    c2.metric("Model Status", "Trained ✅" if st.session_state.pipeline else "Not trained")
    acc = st.session_state.metrics.get("Accuracy")
    c3.metric("Accuracy", f"{acc*100:.1f}%" if acc else "—")
    c4.metric("Predictions Made", len(st.session_state.history))

# ────────────────────────────────────────────
# PAGE 2 — Dataset Overview
# ────────────────────────────────────────────
elif page == "📂 Dataset Overview":
    st.title("📂 Dataset Overview")
    st.markdown("---")

    source = st.radio("Dataset source", ["Default SMS Spam dataset", "Upload a CSV"])
    if source == "Upload a CSV":
        up = st.file_uploader("Upload CSV", type="csv")
        if up:
            st.session_state.df = pd.read_csv(up)
            cols = list(st.session_state.df.columns)
            st.session_state.text_col = st.selectbox("Text column", cols, index=0)
            st.session_state.label_col = st.selectbox("Label column", cols, index=min(1, len(cols)-1))
            st.success("Custom dataset loaded!")
    else:
        if st.session_state.df is None:
            st.session_state.df = load_default()
        st.session_state.text_col = "message"
        st.session_state.label_col = "label"

    df = st.session_state.df
    if df is not None:
        tc, lc = st.session_state.text_col, st.session_state.label_col
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Dataset Info")
            st.write(f"**Rows:** {df.shape[0]:,}  ·  **Columns:** {df.shape[1]}")
            st.write(f"**Text column:** `{tc}`  ·  **Label column:** `{lc}`")
            st.write("**Class counts:**")
            st.dataframe(df[lc].value_counts().rename("count"), use_container_width=True)
        with col2:
            st.subheader("Sample Records")
            st.dataframe(df[[lc, tc]].head(10), use_container_width=True)

# ────────────────────────────────────────────
# PAGE 3 — Text Preprocessing
# ────────────────────────────────────────────
elif page == "🔧 Text Preprocessing":
    st.title("🔧 Text Preprocessing Playground")
    st.markdown("---")
    sample = st.text_area("Enter text to preprocess:",
        "URGENT! You have won a FREE prize worth £1000. Call 08001234567 NOW to claim!")
    method = st.selectbox("Method", ["Lemmatization", "Stemming", "None"])
    key = {"Lemmatization": "lemmatize", "Stemming": "stem", "None": "none"}[method]

    if sample:
        steps = preprocess_steps(sample, key)
        col_a, col_b = st.columns(2)
        col_a.info(f"**Original:**\n\n{steps['original']}")
        col_b.success(f"**Final:**\n\n{steps['final_text']}")

        st.subheader("Step-by-step Pipeline")
        data = {
            "Step": ["1. Lowercase", "2. Clean punctuation", "3. Tokenize",
                     "4. Remove stop words", f"5. {method}"],
            "Output": [
                steps['lowercase'],
                steps['cleaned'],
                str(steps['tokens']),
                str(steps['no_stopwords']),
                str(steps['final_tokens']),
            ]
        }
        st.table(pd.DataFrame(data))

    # Show before/after examples from dataset
    df = st.session_state.df
    if df is not None:
        st.subheader("Dataset Examples — Original vs Cleaned")
        tc = st.session_state.text_col
        samples = df[tc].dropna().head(5)
        rows = []
        for txt in samples:
            rows.append({"Original": txt, "Cleaned": preprocess(str(txt), key)})
        st.table(pd.DataFrame(rows))

# ────────────────────────────────────────────
# PAGE 4 — Data Exploration
# ────────────────────────────────────────────
elif page == "📊 Data Exploration":
    st.title("📊 Data Exploration")
    st.markdown("---")
    df = st.session_state.df
    tc, lc = st.session_state.text_col, st.session_state.label_col

    if df is None:
        st.warning("Load a dataset first.")
    else:
        with st.spinner("Building visualizations …"):
            # Preprocess a sample for word analysis
            sample = df.sample(min(2000, len(df)), random_state=42).copy()
            sample['clean'] = sample[tc].apply(lambda x: preprocess(str(x)))

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Class Distribution")
                st.pyplot(plot_class_distribution(df, lc))
            with col2:
                st.subheader("Top Words")
                st.pyplot(plot_top_words(sample, 'clean', n=15))

            st.subheader("Word Clouds")
            classes = df[lc].unique()
            cols = st.columns(len(classes))
            for i, cls in enumerate(classes):
                with cols[i]:
                    st.pyplot(plot_wordcloud(sample, 'clean', cls, lc))

            st.subheader("Dataset Statistics")
            df['text_length'] = df[tc].astype(str).apply(len)
            st.dataframe(df.groupby(lc)['text_length'].describe().round(1), use_container_width=True)

# ────────────────────────────────────────────
# PAGE 5 — Model Training
# ────────────────────────────────────────────
elif page == "🏋️ Model Training":
    st.title("🏋️ Model Training")
    st.markdown("---")
    df = st.session_state.df
    tc, lc = st.session_state.text_col, st.session_state.label_col

    if df is None:
        st.warning("Load a dataset first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            split = st.slider("Train split %", 50, 90, 80, 5)
            prep = st.selectbox("Preprocessing", ["Lemmatization", "Stemming", "None"])
            prep_key = {"Lemmatization": "lemmatize", "Stemming": "stem", "None": "none"}[prep]
        with col2:
            st.write(f"**Vectorizer:** {vec_choice}")
            st.write(f"**Classifier:** {nb_choice}")
            st.write(f"**Alpha:** {alpha_val}")
            st.write(f"**Train/Test:** {split}/{100-split}")

        if st.button("🚀 Train Model", type="primary"):
            bar = st.progress(0, "Starting …")
            try:
                # Split
                X = df[tc].astype(str)
                y = df[lc].astype(str)
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=(100 - split) / 100, random_state=42, stratify=y)
                bar.progress(20, "Preprocessing text …")

                # Preprocess
                X_train_c = X_train.apply(lambda x: preprocess(x, prep_key))
                X_test_c  = X_test.apply(lambda x: preprocess(x, prep_key))
                bar.progress(50, "Vectorizing …")

                # Vectorizer
                vec = TfidfVectorizer() if vec_choice == "TF-IDF" else CountVectorizer()

                # Classifier
                clf = MultinomialNB(alpha=alpha_val) if nb_choice == "Multinomial NB" else BernoulliNB(alpha=alpha_val)

                pipe = Pipeline([('vec', vec), ('clf', clf)])
                bar.progress(70, "Fitting model …")
                pipe.fit(X_train_c, y_train)

                bar.progress(85, "Evaluating …")
                preds = pipe.predict(X_test_c)
                labels = list(pipe.classes_)

                # Metrics
                avg = 'binary' if len(labels) == 2 else 'macro'
                pos = labels[1] if len(labels) == 2 else None
                kw = dict(average=avg, zero_division=0)
                if pos and avg == 'binary':
                    kw['pos_label'] = pos

                metrics = {
                    "Accuracy":  accuracy_score(y_test, preds),
                    "Precision": precision_score(y_test, preds, **kw),
                    "Recall":    recall_score(y_test, preds, **kw),
                    "F1 Score":  f1_score(y_test, preds, **kw),
                }
                cm = confusion_matrix(y_test, preds)
                cr = classification_report(y_test, preds, zero_division=0)

                vocab_size = len(vec.vocabulary_)
                params = {
                    "Classifier": nb_choice, "Vectorizer": vec_choice,
                    "Alpha": alpha_val, "Preprocessing": prep,
                    "Vocab size": vocab_size,
                    "Train samples": len(X_train), "Test samples": len(X_test),
                }

                # Save to session
                st.session_state.pipeline = pipe
                st.session_state.metrics = metrics
                st.session_state.class_report = cr
                st.session_state.params = params
                st.session_state.cm = cm

                # Persist to disk
                with open("models/trained_model.pkl", "wb") as f:
                    pickle.dump(dict(pipeline=pipe, metrics=metrics,
                                     class_report=cr, params=params, cm=cm), f)

                bar.progress(100, "Done!")
                st.balloons()
                st.success(f"✅ Model trained!  Accuracy = {metrics['Accuracy']*100:.2f}%")

            except Exception as e:
                st.error(f"Training failed: {e}")
                import traceback; st.code(traceback.format_exc())

        # Show current model info
        if st.session_state.pipeline:
            st.subheader("Active Model Parameters")
            st.json(st.session_state.params)

# ────────────────────────────────────────────
# PAGE 6 — Prediction
# ────────────────────────────────────────────
elif page == "🎯 Prediction":
    st.title("🎯 Interactive Prediction")
    st.markdown("---")

    if st.session_state.pipeline is None:
        st.warning("Train a model first on the Model Training page.")
    else:
        pipe = st.session_state.pipeline
        prep_key = {"Lemmatization": "lemmatize", "Stemming": "stem"}.get(
            st.session_state.params.get("Preprocessing", "Lemmatization"), "lemmatize")

        user_text = st.text_area("Enter text to classify:",
            "Congratulations! You won a free iPhone. Click the link to claim now!")

        if st.button("🔮 Predict", type="primary"):
            if not user_text.strip():
                st.error("Please enter some text.")
            else:
                cleaned = preprocess(user_text, prep_key)
                pred = pipe.predict([cleaned])[0]
                proba = pipe.predict_proba([cleaned])[0]
                labels = list(pipe.classes_)
                conf = proba[labels.index(pred)]

                # Display result
                col1, col2 = st.columns(2)
                with col1:
                    color = "🟢" if str(pred).lower() in ['ham', 'positive', '0'] else "🔴"
                    st.markdown(f"### {color} Predicted: **{pred.upper()}**")
                    st.write(f"**Confidence:** {conf*100:.1f}%")
                    st.write(f"**Cleaned input:** `{cleaned}`")
                with col2:
                    st.write("**Class Probabilities:**")
                    prob_df = pd.DataFrame({"Class": labels, "Probability": proba})
                    st.dataframe(prob_df, use_container_width=True)

                # Save to history
                st.session_state.history.insert(0, {
                    "Input": user_text[:80], "Predicted": pred,
                    "Confidence": f"{conf*100:.1f}%"
                })

        if st.session_state.history:
            st.subheader("📜 Prediction History")
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

# ────────────────────────────────────────────
# PAGE 7 — Evaluation
# ────────────────────────────────────────────
elif page == "📈 Evaluation":
    st.title("📈 Model Evaluation")
    st.markdown("---")

    if st.session_state.pipeline is None:
        st.warning("Train a model first.")
    else:
        metrics = st.session_state.metrics
        cm = st.session_state.cm
        labels = list(st.session_state.pipeline.classes_)

        # Metric cards
        cols = st.columns(4)
        for i, (name, val) in enumerate(metrics.items()):
            cols[i].metric(name, f"{val*100:.2f}%")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Confusion Matrix")
            st.pyplot(plot_confusion_matrix(cm, labels))
        with col2:
            st.subheader("Metrics Comparison")
            st.pyplot(plot_metrics_bar(metrics))

        st.subheader("Classification Report")
        st.code(st.session_state.class_report)

        # Downloads
        st.subheader("📥 Downloads")
        dc1, dc2 = st.columns(2)
        with dc1:
            if os.path.exists("models/trained_model.pkl"):
                with open("models/trained_model.pkl", "rb") as f:
                    st.download_button("💾 Download Model (.pkl)", f.read(),
                                       "trained_model.pkl", "application/octet-stream")
        with dc2:
            if os.path.exists("report.pdf"):
                with open("report.pdf", "rb") as f:
                    st.download_button("📄 Download Report (PDF)", f.read(),
                                       "report.pdf", "application/pdf")

# ────────────────────────────────────────────
# PAGE 8 — About / Documentation
# ────────────────────────────────────────────
elif page == "📚 About / Documentation":
    st.title("📚 About This Project")
    st.markdown("---")

    st.header("1. Purpose")
    st.write("""
    This project builds an interactive text classification system using **Naive Bayes**.
    It is designed as an academic portfolio piece demonstrating the full ML lifecycle:
    data loading, preprocessing, exploration, training, evaluation, and live inference.
    """)

    st.header("2. Dataset")
    st.write("""
    The default dataset is the **SMS Spam Collection** from the UCI Machine Learning Repository.
    It contains 5,572 SMS messages labeled as **ham** (legitimate) or **spam**.
    You can also upload your own CSV with any text classification data.
    """)

    st.header("3. Text Preprocessing")
    st.write("""
    - **Lowercase conversion** — normalizes casing  
    - **Punctuation / special character removal** — keeps only letters and spaces  
    - **Tokenization** — splits text into individual words (NLTK word_tokenize)  
    - **Stop word removal** — filters common English filler words  
    - **Lemmatization / Stemming** — reduces words to base forms  
    """)

    st.header("4. Feature Extraction")
    st.write("""
    - **Count Vectorizer (Bag of Words)** — counts how often each word appears  
    - **TF-IDF Vectorizer** — weights words by importance (frequent in document, rare in corpus = high weight)  
    """)

    st.header("5. Naive Bayes Algorithm")
    st.write("Based on **Bayes' Theorem**:")
    st.latex(r"P(C \mid X) = \frac{P(X \mid C) \cdot P(C)}{P(X)}")
    st.write("With the **naive independence assumption**, the likelihood becomes:")
    st.latex(r"P(X \mid C) = \prod_{i=1}^{n} P(x_i \mid C)")
    st.write("""
    - **Multinomial NB** — models word frequency counts; best with TF-IDF or Count Vectorizer  
    - **Bernoulli NB** — models binary word presence/absence  
    - **Laplace Smoothing** adds α to all counts to prevent zero probabilities:
    """)
    st.latex(r"P(w \mid C) = \frac{N_{wC} + \alpha}{N_C + \alpha \cdot V}")

    st.header("6. Evaluation Metrics")
    st.write("""
    | Metric | Formula | Meaning |
    |--------|---------|---------|
    | **Accuracy** | (TP+TN) / Total | Overall correctness |
    | **Precision** | TP / (TP+FP) | How many predicted positives are correct |
    | **Recall** | TP / (TP+FN) | How many actual positives were found |
    | **F1 Score** | 2·(P·R)/(P+R) | Harmonic mean of precision and recall |
    """)

    st.header("7. Results & Observations")
    if st.session_state.pipeline:
        m = st.session_state.metrics
        st.write(f"""
        - **Accuracy:** {m.get('Accuracy',0)*100:.2f}%  
        - **Precision:** {m.get('Precision',0)*100:.2f}%  
        - **Recall:** {m.get('Recall',0)*100:.2f}%  
        - **F1 Score:** {m.get('F1 Score',0)*100:.2f}%  
        
        Naive Bayes works very well for spam detection because spam messages contain
        distinctive keywords (\"free\", \"win\", \"prize\", \"claim\") that create strong
        probability signals separating them from normal messages.
        """)
    else:
        st.info("Train a model to see results here.")

    st.header("8. Conclusion")
    st.write("""
    Naive Bayes provides a fast, effective baseline for text classification.
    Combined with proper NLP preprocessing and TF-IDF feature extraction,
    it achieves excellent performance on SMS spam detection with minimal
    computational overhead — making it ideal for learning and real-world deployment.
    """)
