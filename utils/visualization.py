"""
visualization.py — Chart helpers for the Streamlit text classification app.
All plots use a dark background to match the app theme.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter

# Try importing wordcloud; if missing, word clouds will be skipped gracefully
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False


def _dark_style():
    """Apply a consistent dark style to matplotlib figures."""
    plt.style.use('dark_background')
    plt.rcParams.update({
        'figure.facecolor': '#1A1A2E',
        'axes.facecolor': '#1A1A2E',
        'text.color': '#FAFAFA',
        'axes.labelcolor': '#FAFAFA',
        'xtick.color': '#AAAAAA',
        'ytick.color': '#AAAAAA',
    })


def plot_class_distribution(df, label_col):
    """Bar chart showing the count of each class."""
    _dark_style()
    counts = df[label_col].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['#6C63FF', '#FF6584', '#43E97B', '#FFD700']
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors[:len(counts)])
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f'{val} ({pct:.1f}%)', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
    ax.set_ylabel('Count')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


def plot_top_words(df, text_col, n=15):
    """Horizontal bar chart of the N most frequent words."""
    _dark_style()
    words = []
    for t in df[text_col].dropna():
        words.extend(str(t).split())
    common = Counter(words).most_common(n)
    labels, freqs = zip(*common) if common else ([], [])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(list(reversed(labels)), list(reversed(freqs)), color='#6C63FF')
    ax.set_title(f'Top {n} Most Frequent Words', fontsize=14, fontweight='bold')
    ax.set_xlabel('Frequency')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


def plot_wordcloud(df, text_col, category, label_col):
    """Generate a word cloud image for a specific class label."""
    _dark_style()
    if not HAS_WORDCLOUD:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, 'wordcloud package not installed', ha='center', va='center',
                fontsize=14, color='#FF6584', transform=ax.transAxes)
        ax.axis('off')
        return fig

    subset = df[df[label_col] == category]
    text = ' '.join(subset[text_col].dropna().astype(str))
    if not text.strip():
        text = 'no data'
    cmap = 'spring' if str(category).lower() in ['spam', 'negative', '1'] else 'cool'
    wc = WordCloud(width=800, height=400, background_color='#1A1A2E',
                   colormap=cmap, max_words=80).generate(text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'Word Cloud — {category.upper()}', fontsize=14, fontweight='bold', pad=10)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm, labels):
    """Seaborn heatmap for the confusion matrix."""
    _dark_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=labels, yticklabels=labels, ax=ax,
                cbar=False, annot_kws={'size': 14, 'weight': 'bold'})
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    return fig


def plot_metrics_bar(metrics_dict):
    """Bar chart comparing Accuracy, Precision, Recall, F1."""
    _dark_style()
    names = list(metrics_dict.keys())
    values = [v * 100 for v in metrics_dict.values()]
    colors = ['#6C63FF', '#43E97B', '#FFD700', '#FF6584']
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=colors[:len(names)])
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
    ax.set_ylim(0, 110)
    ax.set_title('Model Performance (%)', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig
