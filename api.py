"""
=============================================================
  Sentiment Analysis — Flask REST API
  Endpoints:
    GET  /               → health check
    POST /predict        → single prediction
    POST /predict/batch  → batch prediction
    GET  /stats          → request statistics
=============================================================
"""

from flask import Flask, request, jsonify
import pickle
import os
import time
from collections import defaultdict

# Import our model utilities
from sentiment_model import clean_text, SentimentPredictor

app = Flask(__name__)

# ── Load model once at startup ─────────────────────────────
MODEL_PATH = "outputs/sentiment_model.pkl"
predictor  = None

def get_predictor():
    global predictor
    if predictor is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at '{MODEL_PATH}'. "
                "Run `python sentiment_model.py` first."
            )
        predictor = SentimentPredictor(MODEL_PATH)
    return predictor


# ── Simple in-memory stats ─────────────────────────────────
stats = defaultdict(int)
stats["start_time"] = time.time()


# ══════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def health():
    """Health check — confirms API is running."""
    return jsonify({
        "status":  "ok",
        "message": "Sentiment Analysis API is running",
        "model":   MODEL_PATH,
        "uptime_seconds": round(time.time() - stats["start_time"], 1),
    })


@app.route("/predict", methods=["POST"])
def predict_single():
    """
    Single text prediction.

    Request body (JSON):
        { "text": "Your review here" }

    Response:
        {
            "text":      "Your review here",
            "sentiment": "positive",
            "emoji":     "😊",
            "status":    "ok"
        }
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in JSON body."}), 400

    text = str(data["text"]).strip()
    if not text:
        return jsonify({"error": "Text field is empty."}), 400

    try:
        result = get_predictor().predict(text)
        stats["total_requests"] += 1
        stats[result["sentiment"]] += 1
        return jsonify({**result, "status": "ok"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction (up to 100 texts).

    Request body (JSON):
        { "texts": ["review 1", "review 2", ...] }

    Response:
        {
            "results": [ { "text": ..., "sentiment": ..., "emoji": ... }, ... ],
            "count":   2,
            "status":  "ok"
        }
    """
    data = request.get_json(silent=True)
    if not data or "texts" not in data:
        return jsonify({"error": "Missing 'texts' field (list) in JSON body."}), 400

    texts = data["texts"]
    if not isinstance(texts, list) or len(texts) == 0:
        return jsonify({"error": "'texts' must be a non-empty list."}), 400
    if len(texts) > 100:
        return jsonify({"error": "Maximum 100 texts per batch request."}), 400

    try:
        p = get_predictor()
        results = [p.predict(str(t)) for t in texts]
        stats["total_requests"] += len(texts)
        for r in results:
            stats[r["sentiment"]] += 1
        return jsonify({"results": results, "count": len(results), "status": "ok"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def get_stats():
    """Return cumulative request statistics."""
    total = stats["total_requests"] or 1
    return jsonify({
        "total_requests": stats["total_requests"],
        "positive":       stats["positive"],
        "negative":       stats["negative"],
        "neutral":        stats["neutral"],
        "positive_pct":   round(stats["positive"] / total * 100, 1),
        "negative_pct":   round(stats["negative"] / total * 100, 1),
        "neutral_pct":    round(stats["neutral"]  / total * 100, 1),
        "uptime_seconds": round(time.time() - stats["start_time"], 1),
        "status":         "ok",
    })


# ══════════════════════════════════════════════════════════
#  RUN
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 45)
    print("  Sentiment Analysis API")
    print("  Running on http://127.0.0.1:5000")
    print("  Endpoints:")
    print("    GET  /")
    print("    POST /predict")
    print("    POST /predict/batch")
    print("    GET  /stats")
    print("=" * 45)
    app.run(debug=True, host="0.0.0.0", port=5000)
