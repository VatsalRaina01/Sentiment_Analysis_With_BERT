# 🍽️ Swiggy Sentiment Analysis Platform

> **Production-ready ML pipeline** for classifying food delivery reviews as Positive or Negative, featuring dual-model experimentation (RNN → DistilBERT), agreement-based labeling, and a real-time FastAPI inference service.

---

## 🎯 Problem Statement

Online food delivery platforms generate millions of unstructured reviews daily, but raw star ratings are noisy and often misaligned with actual review text. This project builds **a robust sentiment classification system** that:

1. **Resolves label noise** — Uses an agreement-based labeling strategy that cross-references star ratings with TextBlob semantic analysis, retaining only high-confidence samples.
2. **Iterates on model quality** — Starts with a baseline RNN, then upgrades to a fine-tuned DistilBERT transformer for production deployment.
3. **Serves predictions in real-time** — Exposes a FastAPI endpoint for single-review inference, containerized with Docker.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Sentiment Analysis Platform             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │ Raw CSV  │───▶│ Data Cleaning│───▶│  Preprocessing   │   │
│  │ (Swiggy) │    │ + Agreement  │    │  (DistilBERT     │   │
│  │          │    │   Labeling   │    │   Tokenizer)     │   │
│  └──────────┘    └──────────────┘    └────────┬─────────┘   │
│                                               │             │
│                                               ▼             │
│                                      ┌────────────────┐     │
│                                      │  Fine-Tuning   │     │
│                                      │  DistilBERT    │     │
│                                      │  (3 Epochs)    │     │
│                                      └───────┬────────┘     │
│                                              │              │
│                    ┌─────────────────────────┐│              │
│                    │                         ▼│              │
│              ┌─────┴─────┐          ┌────────────────┐      │
│              │  FastAPI   │◀─────── │ Saved Model    │      │
│              │  /predict  │         │ + Tokenizer    │      │
│              └────────────┘         └────────────────┘      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 🗂️ Project Structure

```
sentiment-analysis/
│
├── app/
│   └── main.py                # FastAPI application (health check + /predict endpoint)
│
├── src/
│   ├── data_cleaning.py       # Agreement-based labeling (Rating × Semantic Analysis)
│   ├── preprocessing.py       # DistilBERT tokenization & text cleaning
│   ├── model.py               # SentimentModel class (train, evaluate, predict, save/load)
│   └── pipeline.py            # End-to-end: clean → preprocess → train → evaluate → save
│
├── models/                    # Saved model artifacts (safetensors, tokenizer, Keras model)
├── data/                      # (Optional) additional datasets
├── tests/                     # Unit tests (pytest)
│
├── Sentiment_analysis_with_RNN.ipynb   # Baseline RNN notebook (72% accuracy)
├── swiggy.csv                 # Raw dataset (~750K)
├── swiggy_cleaned.csv         # Cleaned dataset after agreement filtering (~448K)
│
├── Dockerfile                 # Production container (Python 3.9-slim + Uvicorn)
├── requirements.txt           # Python dependencies
└── README.md
```

---

## 🔬 Technical Deep Dive

### 1. Data Cleaning — Agreement-Based Labeling

The raw Swiggy dataset contains `Avg Rating` (1–5 stars) and free-text `Review`. Naively thresholding on rating alone introduces label noise (e.g., a 4-star review with "terrible delivery, food was cold").

**Solution:** A dual-signal approach in [`data_cleaning.py`](src/data_cleaning.py):

| Signal | Method | Positive if... |
|--------|--------|----------------|
| Rating-based | Threshold on `Avg Rating` | Rating > 3.5 |
| Text-based | TextBlob polarity analysis | Polarity > 0 |

Only samples where **both signals agree** are retained, discarding ambiguous reviews. This trades dataset size for label quality — a critical decision for downstream model reliability.

### 2. Model Evolution

| Model | Architecture | Test Accuracy | Notes |
|-------|-------------|---------------|-------|
| **Baseline RNN** | `Embedding(5000, 16) → SimpleRNN(64) → Dense(1, sigmoid)` | **72%** | Quick prototype in notebook |
| **DistilBERT** | `distilbert-base-uncased` fine-tuned with `seq_classif_dropout=0.3` | **Higher** | Production model, AdamW optimizer (lr=5e-5, weight_decay=0.01) |

### 3. Preprocessing Pipeline

- **Text cleaning:** Lowercase → regex strip non-alphanumeric characters
- **Tokenization:** DistilBERT WordPiece tokenizer, `max_length=128`, padding + truncation
- **Split:** 80/20 stratified train-val split

### 4. Inference API

The FastAPI service loads saved model artifacts at startup and exposes:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | `GET` | Health check + model load status |
| `/predict` | `POST` | Single-review sentiment prediction |

**Request:**
```json
{
  "review": "The biryani was absolutely delicious and arrived hot!"
}
```

**Response:**
```json
{
  "sentiment": "Positive",
  "probability": 0.94
}
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- ~2GB disk space (for DistilBERT weights)
- GPU optional but recommended for training

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/sentiment-analysis.git
cd sentiment-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Train the Model

```bash
python -m src.pipeline
```

This will:
1. Clean the raw data using agreement-based labeling
2. Tokenize reviews with DistilBERT
3. Fine-tune for 3 epochs
4. Save model artifacts to `models/`

### Run the API Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then visit: **http://localhost:8000/docs** for the interactive Swagger UI.

### Docker Deployment

```bash
# Build
docker build -t sentiment-analysis .

# Run
docker run -p 8000:8000 sentiment-analysis
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Source** | Swiggy food delivery reviews |
| **Raw size** | ~750 KB, 10 columns |
| **Cleaned size** | ~448 KB (after agreement filtering) |
| **Features** | ID, Area, City, Restaurant Price, Avg Rating, Total Rating, Food Item, Food Type, Delivery Time, Review |
| **Label** | `sentiment` (0 = Negative, 1 = Positive) |

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| **Deep Learning** | PyTorch, TensorFlow/Keras |
| **NLP** | HuggingFace Transformers (DistilBERT), TextBlob |
| **Data** | Pandas, NumPy, Scikit-learn |
| **API** | FastAPI, Uvicorn, Pydantic |
| **Containerization** | Docker (Python 3.9-slim) |
| **Testing** | pytest |

---

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).
