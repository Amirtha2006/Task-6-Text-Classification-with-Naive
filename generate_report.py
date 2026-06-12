"""
generate_report.py — Train default model, save pickle, generate PDF report.
Run:  python generate_report.py
"""
import os, pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from utils.preprocessing import preprocess, setup_nltk
from utils.visualization import plot_confusion_matrix, plot_metrics_bar


def build_report():
    print("Setting up NLTK …")
    setup_nltk()
    os.makedirs("models", exist_ok=True)
    os.makedirs("dataset", exist_ok=True)

    csv_path = "dataset/spam.csv"
    if not os.path.exists(csv_path):
        print("Dataset not found — downloading …")
        from download_dataset import download_and_extract_spam_dataset
        download_and_extract_spam_dataset()

    if not os.path.exists(csv_path):
        print("ERROR: Could not get dataset.")
        return False

    print("Loading dataset …")
    df = pd.read_csv(csv_path)
    X = df["message"].astype(str)
    y = df["label"].astype(str)

    print("Splitting 80/20 …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print("Preprocessing text …")
    X_train_c = X_train.apply(lambda x: preprocess(x, 'lemmatize'))
    X_test_c  = X_test.apply(lambda x: preprocess(x, 'lemmatize'))

    print("Training TF-IDF + Multinomial NB …")
    vec = TfidfVectorizer()
    clf = MultinomialNB(alpha=1.0)
    pipe = Pipeline([('vec', vec), ('clf', clf)])
    pipe.fit(X_train_c, y_train)

    print("Evaluating …")
    preds = pipe.predict(X_test_c)
    labels = list(pipe.classes_)
    pos = 'spam' if 'spam' in labels else labels[1]

    metrics = {
        "Accuracy":  accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, pos_label=pos, average='binary', zero_division=0),
        "Recall":    recall_score(y_test, preds, pos_label=pos, average='binary', zero_division=0),
        "F1 Score":  f1_score(y_test, preds, pos_label=pos, average='binary', zero_division=0),
    }
    cm = confusion_matrix(y_test, preds)
    cr = classification_report(y_test, preds, zero_division=0)

    params = {
        "Classifier": "Multinomial NB", "Vectorizer": "TF-IDF",
        "Alpha": 1.0, "Preprocessing": "Lemmatization",
        "Vocab size": len(vec.vocabulary_),
        "Train samples": len(X_train), "Test samples": len(X_test),
    }

    # Save model
    print("Saving model pickle …")
    with open("models/trained_model.pkl", "wb") as f:
        pickle.dump(dict(pipeline=pipe, metrics=metrics,
                         class_report=cr, params=params, cm=cm), f)

    # Save chart images
    print("Saving charts …")
    fig_cm = plot_confusion_matrix(cm, labels)
    fig_cm.savefig("models/confusion_matrix.png", dpi=100)

    fig_met = plot_metrics_bar(metrics)
    fig_met.savefig("models/metrics_chart.png", dpi=100)

    # Generate PDF report
    print("Generating report.pdf …")
    try:
        from utils.pdf_generator import generate_report_pdf
        dataset_info = {
            "name": "SMS Spam Dataset",
            "total_records": len(df),
            "label_column": "label",
            "text_column": "message",
            "class_balance": f"Ham: {df['label'].value_counts(normalize=True)['ham']*100:.1f}%, Spam: {df['label'].value_counts(normalize=True)['spam']*100:.1f}%",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
        generate_report_pdf(
            "report.pdf", dataset_info, params, metrics, cr,
            "models/confusion_matrix.png", "models/metrics_chart.png")
        print("✅ report.pdf generated!")
    except Exception as e:
        print(f"PDF generation skipped: {e}")

    # Print results
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  {k}: {v*100:.2f}%")
    print(f"\n  Model saved to: models/trained_model.pkl")
    print("=" * 50)
    return True


if __name__ == "__main__":
    build_report()
