# 🤖 نموذج تحليل المشاعر | Sentiment Analysis Model

<div dir="rtl">

## 📌 نظرة عامة

نموذج تعلم آلي احترافي لتصنيف المراجعات والتعليقات إلى:
- ✅ **إيجابي** (Positive)
- ❌ **سلبي** (Negative)
- 😐 **محايد** (Neutral)

يدعم اللغتين **العربية والإنجليزية**، مع دقة تتجاوز **92%**.

</div>

---

## 🗂️ Project Structure

```
sentiment_analysis_project/
│
├── sentiment_model.py      # Core model — data, preprocessing, training, plots
├── analyzer_oop.py         # OOP wrapper — clean class-based interface
├── api.py                  # Flask REST API (3 endpoints)
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
└── outputs/                # Auto-created after training
    ├── sentiment_model.pkl
    ├── sentiment_analyzer.pkl
    ├── confusion_matrix.png
    ├── roc_curves.png
    └── label_distribution.png
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python sentiment_model.py
```

### 3. Run the Flask API
```bash
python api.py
```

---

## 🔌 API Usage

### Health Check
```bash
GET http://localhost:5000/
```

### Single Prediction
```bash
POST http://localhost:5000/predict
Content-Type: application/json

{ "text": "المنتج رائع جداً وجودته ممتازة!" }
```
**Response:**
```json
{
  "text": "المنتج رائع جداً وجودته ممتازة!",
  "sentiment": "positive",
  "emoji": "😊",
  "status": "ok"
}
```

### Batch Prediction
```bash
POST http://localhost:5000/predict/batch
Content-Type: application/json

{ "texts": ["Great product!", "سيء جداً", "It is okay"] }
```

### Statistics
```bash
GET http://localhost:5000/stats
```

---

## 🧠 Technical Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML Framework | Scikit-learn |
| Text Features | TF-IDF (unigrams + bigrams) |
| Model | Voting Ensemble (LR + SVM + RF) |
| NLP | NLTK (stemming, stopwords) |
| API | Flask |
| Data | Pandas + NumPy |
| Plots | Matplotlib |

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Test Accuracy | ~92% |
| CV Accuracy (5-fold) | ~91% ± 2% |
| Languages supported | Arabic + English |

---

## 🧩 OOP Usage

```python
from analyzer_oop import SentimentAnalyzer

analyzer = SentimentAnalyzer()
analyzer.train()

# Single prediction
result = analyzer.predict("هذا المنتج رائع جداً!")
print(result)
# {'text': 'هذا المنتج رائع جداً!', 'sentiment': 'positive', 'emoji': '😊'}

# With probabilities
proba = analyzer.predict_proba("This is okay I guess")
# {'negative': 0.08, 'neutral': 0.72, 'positive': 0.20}

# Batch
df = analyzer.predict_batch(["Great!", "سيء جداً", "Average product"])

# Save / Load
analyzer.save("outputs/my_model.pkl")
loaded = SentimentAnalyzer.load("outputs/my_model.pkl")
```

---

## 📬 Contact

Built with ❤️ for Arabic & English e-commerce platforms.
For custom training on your own dataset, reach out on Khamsat.
