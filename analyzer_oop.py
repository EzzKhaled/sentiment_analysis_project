"""
=============================================================
  SentimentAnalyzer — OOP Wrapper
  Demonstrates clean class design, encapsulation, and
  a proper train → evaluate → save → load lifecycle.
=============================================================
"""

import os
import pickle
import json
from datetime import datetime
from sentiment_model import (
    build_dataset, build_pipeline, clean_text,
    plot_confusion_matrix, plot_roc_curves, plot_label_distribution,
    OUT_DIR
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pandas as pd


class SentimentAnalyzer:
    """
    Full lifecycle sentiment classifier.

    Usage:
        analyzer = SentimentAnalyzer()
        analyzer.train()
        result = analyzer.predict("المنتج رائع جداً!")
        analyzer.save("my_model.pkl")

        loaded = SentimentAnalyzer.load("my_model.pkl")
        print(loaded.predict("Great product!"))
    """

    VERSION = "1.0.0"
    LABELS  = ["positive", "negative", "neutral"]
    EMOJI   = {"positive": "😊", "negative": "😞", "neutral": "😐"}

    # ── constructor ───────────────────────────────────────

    def __init__(self):
        self._pipeline      = None
        self._lr_pipeline   = None   # for ROC / probabilities
        self._metadata: dict = {}
        self._trained        = False

    # ── public interface ──────────────────────────────────

    def train(self, n_copies: int = 8, test_size: float = 0.20) -> dict:
        """Build dataset, train ensemble, generate reports. Returns metrics."""

        print(f"\n[SentimentAnalyzer v{self.VERSION}] Training …")

        df = build_dataset(n_copies)
        df["clean"] = df["text"].apply(clean_text)

        X = df["clean"].values
        y = df["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Main ensemble
        self._pipeline = build_pipeline()
        self._pipeline.fit(X_train, y_train)

        # LR only (for predict_proba / ROC)
        self._lr_pipeline = Pipeline([
            ("tfidf", self._pipeline.named_steps["tfidf"]),
            ("clf", LogisticRegression(max_iter=1000, C=1.5, random_state=42)),
        ])
        self._lr_pipeline.fit(X_train, y_train)

        # Evaluate
        y_pred  = self._pipeline.predict(X_test)
        y_proba = self._lr_pipeline.predict_proba(X_test)
        acc     = accuracy_score(y_test, y_pred)

        # Plots
        os.makedirs(OUT_DIR, exist_ok=True)
        plot_label_distribution(df, f"{OUT_DIR}/label_distribution.png")
        plot_confusion_matrix(y_test, y_pred, self.LABELS,
                              f"{OUT_DIR}/confusion_matrix.png")
        plot_roc_curves(y_test, y_proba, self.LABELS,
                        f"{OUT_DIR}/roc_curves.png")

        report = classification_report(y_test, y_pred,
                                       target_names=self.LABELS,
                                       output_dict=True)

        self._metadata = {
            "version":       self.VERSION,
            "trained_at":    datetime.now().isoformat(timespec="seconds"),
            "n_samples":     len(df),
            "test_accuracy": round(acc, 4),
            "report":        report,
        }
        self._trained = True

        print(f"  Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
        print("  Plots saved to ./outputs/")
        print("  Training complete ✓\n")

        return self._metadata

    def predict(self, text: str) -> dict:
        """Predict sentiment for a single text string."""
        self._check_trained()
        cleaned = clean_text(str(text))
        label   = self._pipeline.predict([cleaned])[0]
        return {
            "text":      text,
            "sentiment": label,
            "emoji":     self.EMOJI[label],
        }

    def predict_batch(self, texts: list) -> pd.DataFrame:
        """Predict sentiment for a list of texts. Returns a DataFrame."""
        self._check_trained()
        return pd.DataFrame([self.predict(t) for t in texts])

    def predict_proba(self, text: str) -> dict:
        """Return class probabilities (uses LR sub-model)."""
        self._check_trained()
        cleaned = clean_text(str(text))
        proba   = self._lr_pipeline.predict_proba([cleaned])[0]
        classes = self._lr_pipeline.classes_
        return {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

    # ── persistence ───────────────────────────────────────

    def save(self, path: str = "outputs/sentiment_analyzer.pkl"):
        """Serialise the trained model to disk."""
        self._check_trained()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        # Also export metadata as JSON
        meta_path = path.replace(".pkl", "_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)
        print(f"Model saved → {path}")
        print(f"Metadata   → {meta_path}")

    @classmethod
    def load(cls, path: str = "outputs/sentiment_analyzer.pkl") -> "SentimentAnalyzer":
        """Load a previously saved SentimentAnalyzer from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No model at '{path}'. Train and save one first."
            )
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"Model loaded ← {path}")
        return obj

    def summary(self) -> None:
        """Print a short summary of the trained model."""
        self._check_trained()
        m = self._metadata
        print(f"\n{'─'*40}")
        print(f"  SentimentAnalyzer v{m['version']}")
        print(f"  Trained   : {m['trained_at']}")
        print(f"  Samples   : {m['n_samples']}")
        print(f"  Accuracy  : {m['test_accuracy']*100:.1f}%")
        print(f"{'─'*40}\n")

    # ── private helpers ───────────────────────────────────

    def _check_trained(self):
        if not self._trained or self._pipeline is None:
            raise RuntimeError("Model not trained. Call .train() first.")


# ══════════════════════════════════════════════════════════
#  Demo
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    analyzer.train()
    analyzer.summary()

    demos = [
        "هذا المنتج رائع جداً، أنصح به!",
        "Terrible quality, never buying again.",
        "It is okay, nothing special.",
        "أسوأ تجربة شراء في حياتي.",
        "Excellent! Fast delivery and great build.",
    ]

    print("Demo Predictions with Probabilities\n" + "─"*45)
    for text in demos:
        result = analyzer.predict(text)
        proba  = analyzer.predict_proba(text)
        prob_str = "  ".join(
            f"{k}: {v:.0%}" for k, v in sorted(proba.items(), key=lambda x: -x[1])
        )
        print(f"{result['emoji']}  {result['sentiment']:8s}  |  {prob_str}")
        print(f"    \"{text}\"")

    analyzer.save("outputs/sentiment_analyzer.pkl")
