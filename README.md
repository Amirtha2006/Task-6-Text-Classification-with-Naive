# Text Classification with Naive Bayes

A Streamlit web application for text classification using the Naive Bayes algorithm.
Demonstrates the full ML pipeline: data loading, preprocessing, EDA, training, prediction, and evaluation.

## Project Structure

```
├── .streamlit/config.toml    # Dark theme
├── app.py                    # Main Streamlit app (8 pages)
├── download_dataset.py       # UCI dataset downloader
├── generate_report.py        # CLI script to train model + generate PDF report
├── requirements.txt          # Python dependencies
├── utils/
│   ├── preprocessing.py      # Text cleaning, tokenization, stemming/lemmatization
│   └── visualization.py      # Charts: distributions, word clouds, confusion matrix
├── dataset/
│   └── spam.csv              # SMS Spam Collection (auto-downloaded)
├── models/
│   └── trained_model.pkl     # Saved model pipeline
└── report.pdf                # Generated evaluation report
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Features

- **8 interactive pages**: Dashboard, Dataset Overview, Preprocessing, EDA, Training, Prediction, Evaluation, Documentation
- **Sidebar controls**: Choose TF-IDF vs Count Vectorizer, Multinomial vs Bernoulli NB, adjust smoothing
- **CSV upload**: Bring your own text classification dataset
- **Word clouds & charts**: Dark-themed matplotlib visualizations
- **Live predictions**: Classify custom text with confidence scores and history tracking
- **Model download**: Export trained model as .pkl file
- **PDF report**: Downloadable evaluation report

## Algorithm

Uses Naive Bayes classification based on Bayes' Theorem with the naive independence assumption.
Supports Multinomial NB (word frequencies) and Bernoulli NB (binary word presence).
