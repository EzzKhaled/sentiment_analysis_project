"""
=============================================================
  Sentiment Analysis Model — Arabic & English
  Author  : Your Name
  Version : 1.0.0
  Stack   : Python · Scikit-learn · NLTK · Pandas · Matplotlib
=============================================================
"""

import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")          # headless — no display required
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.preprocessing import LabelBinarizer

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── Download NLTK data once ────────────────────────────────
for pkg in ["stopwords", "punkt", "punkt_tab"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════
#  1. DATASET  (built-in realistic samples)
# ══════════════════════════════════════════════════════════

SAMPLES = [
    # ── Positive English ──
    ("This product is absolutely amazing! Best purchase ever.", "positive"),
    ("Excellent quality, fast shipping. Will definitely buy again.", "positive"),
    ("I love this! Works perfectly and looks great.", "positive"),
    ("Outstanding customer service. Very happy with my order.", "positive"),
    ("Great value for money. Highly recommend to everyone.", "positive"),
    ("Perfect fit, beautiful design. Exceeded my expectations!", "positive"),
    ("Super fast delivery and the item is exactly as described.", "positive"),
    ("Five stars! This is everything I hoped for.", "positive"),
    ("Incredible product. My family loves it.", "positive"),
    ("Best thing I have bought this year. Very satisfied.", "positive"),
    # ── Negative English ──
    ("Terrible quality. Broke after one day. Total waste of money.", "negative"),
    ("Very disappointed. Nothing like the pictures shown.", "negative"),
    ("Awful experience. Customer service ignored my complaint.", "negative"),
    ("Product arrived damaged and smells horrible.", "negative"),
    ("Do not buy this. Complete scam and very poor quality.", "negative"),
    ("Worst purchase ever. Returned immediately.", "negative"),
    ("Stopped working after a week. Very frustrating.", "negative"),
    ("Misleading description. Not worth even one star.", "negative"),
    ("Horrible packaging. Item was broken inside.", "negative"),
    ("Extremely poor quality. Would not recommend to anyone.", "negative"),
    # ── Neutral English ──
    ("The product is okay. Nothing special but does the job.", "neutral"),
    ("Average quality. Delivery was on time.", "neutral"),
    ("It works as expected. Nothing more, nothing less.", "neutral"),
    ("Decent product for the price. Could be better.", "neutral"),
    ("Not bad but not great either. Just average.", "neutral"),
    ("Product is fine. Packaging could be improved.", "neutral"),
    ("Meets basic requirements. No complaints so far.", "neutral"),
    ("Standard quality. Arrived on time.", "neutral"),
    # ── Positive Arabic ──
    ("المنتج رائع جداً، أنصح به بشدة!", "positive"),
    ("جودة ممتازة وتوصيل سريع، سأشتري مرة أخرى.", "positive"),
    ("أفضل منتج اشتريته هذا العام، شكراً جزيلاً.", "positive"),
    ("خدمة عملاء احترافية ومنتج يستحق كل ريال.", "positive"),
    ("جميل جداً وعملي، زوجتي أحبته كثيراً.", "positive"),
    ("وصل بسرعة كبيرة وكما هو موضح بالصور تماماً.", "positive"),
    ("ممتاز ممتاز ممتاز، أنصح الجميع بالشراء.", "positive"),
    ("منتج قوي وعالي الجودة، سعيد جداً بالشراء.", "positive"),
    # ── Negative Arabic ──
    ("منتج سيء جداً، انكسر بعد يوم واحد فقط.", "negative"),
    ("لا أنصح بهذا المنتج أبداً، مضيعة للمال.", "negative"),
    ("جودة رديئة وخدمة العملاء لا تستجيب.", "negative"),
    ("وصل مكسوراً ولم يتم الرد على شكوايي.", "negative"),
    ("أسوأ تجربة شراء في حياتي، لن أتعامل معهم مجدداً.", "negative"),
    ("المنتج لا يشبه الصور للأسف، محتال.", "negative"),
    ("توقف عن العمل بعد أسبوع واحد فقط.", "negative"),
    ("خسارة كاملة، لا أنصح أي أحد بالشراء.", "negative"),
    # ── Neutral Arabic ──
    ("المنتج مقبول، ليس ممتازاً وليس سيئاً.", "neutral"),
    ("جودة عادية مقارنة بالسعر، التوصيل كان في الوقت.", "neutral"),
    ("يؤدي الغرض المطلوب، لا أكثر ولا أقل.", "neutral"),
    ("منتج متوسط الجودة، التغليف بسيط.", "neutral"),
    ("عادي، يوجد أفضل منه بنفس السعر.", "neutral"),
]


def build_dataset(n_copies: int = 8) -> pd.DataFrame:
    """Expand built-in samples so we have a realistic dataset size."""
    rows = SAMPLES * n_copies
    df = pd.DataFrame(rows, columns=["text", "label"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════
#  2. TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════

stemmer = PorterStemmer()
try:
    EN_STOP = set(stopwords.words("english"))
except Exception:
    EN_STOP = set()

AR_STOP = {
    "في", "من", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك",
    "التي", "الذي", "وهو", "وهي", "أن", "كان", "كانت", "لا", "ما",
    "لم", "إن", "أو", "و", "أي", "كل", "قد", "له", "لها",
}


def clean_text(text: str) -> str:
    """Normalise, strip noise, stem English tokens."""
    text = str(text).lower().strip()
    # remove URLs, emails, digits, punctuation
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text)

    tokens = text.split()
    cleaned = []
    for tok in tokens:
        if tok in EN_STOP or tok in AR_STOP:
            continue
        if len(tok) < 2:
            continue
        # Only stem ASCII (English) tokens
        if all(ord(c) < 128 for c in tok):
            tok = stemmer.stem(tok)
        cleaned.append(tok)
    return " ".join(cleaned)


# ══════════════════════════════════════════════════════════
#  3. MODEL — Voting Ensemble (LR + SVM + RF)
# ══════════════════════════════════════════════════════════

def build_pipeline() -> Pipeline:
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15_000,
        sublinear_tf=True,
        min_df=2,
    )
    lr  = LogisticRegression(max_iter=1000, C=1.5, random_state=42)
    svm = LinearSVC(max_iter=2000, C=1.0, random_state=42)
    rf  = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("svm", svm), ("rf", rf)],
        voting="hard",
    )
    return Pipeline([("tfidf", tfidf), ("clf", ensemble)])


# ══════════════════════════════════════════════════════════
#  4. PLOTS
# ══════════════════════════════════════════════════════════

COLORS = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def plot_confusion_matrix(y_true, y_pred, labels, path: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    thresh = cm.max() / 2.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=13)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Saved → {path}")


def plot_roc_curves(y_true, y_proba, labels, path: str):
    lb = LabelBinarizer()
    y_bin = lb.fit_transform(y_true)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, lbl in enumerate(lb.classes_):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc = roc_auc_score(y_bin[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, label=f"{lbl}  (AUC = {auc:.2f})",
                color=COLORS.get(lbl, "#888"), linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — One vs Rest", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Saved → {path}")


def plot_label_distribution(df: pd.DataFrame, path: str):
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=[COLORS.get(l, "#888") for l in counts.index],
                  edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, str(val),
                ha="center", va="bottom", fontsize=11)
    ax.set_title("Dataset Label Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sentiment", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Saved → {path}")


# ══════════════════════════════════════════════════════════
#  5. TRAINING + EVALUATION
# ══════════════════════════════════════════════════════════

def train_and_evaluate():
    print("\n" + "=" * 55)
    print("  Sentiment Analysis Model — Training Pipeline")
    print("=" * 55)

    # ── Data ──────────────────────────────────────────────
    print("\n[1/5] Building dataset …")
    df = build_dataset()
    df["clean"] = df["text"].apply(clean_text)
    print(f"      Total samples : {len(df)}")
    print(df["label"].value_counts().to_string())
    plot_label_distribution(df, f"{OUT_DIR}/label_distribution.png")

    X = df["clean"].values
    y = df["label"].values
    labels = ["positive", "negative", "neutral"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ── Train ─────────────────────────────────────────────
    print("\n[2/5] Training ensemble model …")
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    print("      Model trained ✓")

    # ── Cross-validation ──────────────────────────────────
    print("\n[3/5] Cross-validation (5-fold) …")
    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"      CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Evaluation ────────────────────────────────────────
    print("\n[4/5] Evaluating on test set …")
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n      Test Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print("\n" + classification_report(y_test, y_pred, target_names=labels))

    plot_confusion_matrix(y_test, y_pred, labels,
                          f"{OUT_DIR}/confusion_matrix.png")

    # ROC — LR only (supports predict_proba in the pipeline)
    lr_pipe = Pipeline([
        ("tfidf", pipe.named_steps["tfidf"]),
        ("clf", LogisticRegression(max_iter=1000, C=1.5, random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)
    y_proba = lr_pipe.predict_proba(X_test)
    plot_roc_curves(y_test, y_proba, labels,
                    f"{OUT_DIR}/roc_curves.png")

    # ── Save ──────────────────────────────────────────────
    print("\n[5/5] Saving model …")
    model_path = f"{OUT_DIR}/sentiment_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(pipe, f)
    print(f"      Model saved → {model_path}")

    print("\n" + "=" * 55)
    print("  Training complete!")
    print("=" * 55 + "\n")

    return pipe


# ══════════════════════════════════════════════════════════
#  6. INFERENCE HELPER
# ══════════════════════════════════════════════════════════

class SentimentPredictor:
    """Load a saved model and predict single texts or batches."""

    EMOJI = {"positive": "😊", "negative": "😞", "neutral": "😐"}

    def __init__(self, model_path: str = "outputs/sentiment_model.pkl"):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        label = self.model.predict([cleaned])[0]
        return {
            "text":      text,
            "sentiment": label,
            "emoji":     self.EMOJI[label],
        }

    def predict_batch(self, texts: list) -> pd.DataFrame:
        results = [self.predict(t) for t in texts]
        return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════
#  7. ENTRY POINT
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    pipe = train_and_evaluate()

    predictor = SentimentPredictor()

    demo = [
        "This product is absolutely fantastic!",
        "منتج سيء جداً، لن أشتري منهم مجدداً.",
        "It's okay, nothing special really.",
        "أفضل منتج اشتريته في حياتي، شكراً!",
        "Terrible. Broke after one use.",
    ]

    print("─" * 45)
    print("  Demo Predictions")
    print("─" * 45)
    for item in predictor.predict_batch(demo).itertuples(index=False):
        print(f"{item.emoji}  [{item.sentiment:8s}]  {item.text}")
    print("─" * 45)
