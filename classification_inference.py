# Refactored classification inference with caching and error handling
import os
import pickle
import re
import string
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification


def preprocess_text(text: str) -> str:
    """Clean and normalize text"""
    text = text.lower()
    text = ' '.join(text.split())
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    return text


class CategoryPredictor:
    """Singleton class to load and cache classification models"""
    _baseline_loaded = False
    _distilbert_loaded = False
    baseline_vectorizer = None
    baseline_model = None
    baseline_label_encoder = None
    distilbert_model = None
    distilbert_tokenizer = None
    distilbert_label_encoder = None
    device = None

    @classmethod
    def load_baseline(cls, path: str = "baseline_model.pkl"):
        if cls._baseline_loaded:
            return
        if not os.path.exists(path):
            raise FileNotFoundError(f"Baseline model file not found at {path}")
        with open(path, "rb") as f:
            data = pickle.load(f)
        cls.baseline_vectorizer = data.get("vectorizer")
        cls.baseline_model = data.get("model")
        cls.baseline_label_encoder = data.get("label_encoder")
        cls._baseline_loaded = True

    @classmethod
    def load_distilbert(cls, model_dir: str = "./distilbert_classifier"):
        if cls._distilbert_loaded:
            return
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"DistilBERT model directory not found at {model_dir}")
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.distilbert_tokenizer = DistilBertTokenizer.from_pretrained(model_dir)
        cls.distilbert_model = DistilBertForSequenceClassification.from_pretrained(model_dir).to(cls.device)
        # Load label encoder if present
        le_path = os.path.join(model_dir, "label_encoder.pkl")
        if os.path.exists(le_path):
            with open(le_path, "rb") as f:
                cls.distilbert_label_encoder = pickle.load(f)
        cls._distilbert_loaded = True

    @classmethod
    def predict_baseline(cls, text: str) -> str:
        """Predict category using baseline model"""
        cls.load_baseline()
        if not (cls.baseline_vectorizer and cls.baseline_model and cls.baseline_label_encoder):
            raise RuntimeError("Baseline components not properly loaded")
        cleaned = preprocess_text(text)
        vec = cls.baseline_vectorizer.transform([cleaned])
        pred_idx = cls.baseline_model.predict(vec)[0]
        category = cls.baseline_label_encoder.inverse_transform([pred_idx])[0]
        return category

    @classmethod
    def predict_distilbert(cls, text: str) -> str:
        """Predict category using DistilBERT model"""
        cls.load_distilbert()
        if not (cls.distilbert_model and cls.distilbert_tokenizer):
            raise RuntimeError("DistilBERT components not properly loaded")
        inputs = cls.distilbert_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
        inputs = {k: v.to(cls.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = cls.distilbert_model(**inputs)
        logits = outputs.logits
        pred_idx = int(torch.argmax(logits, dim=1).item())
        if cls.distilbert_label_encoder:
            category = cls.distilbert_label_encoder.inverse_transform([pred_idx])[0]
        else:
            category = str(pred_idx)
        return category

# Example usage (for quick sanity check)
if __name__ == "__main__":
    sample = "No tap water supply"
    try:
        print("Baseline prediction:", CategoryPredictor.predict_baseline(sample))
    except Exception as e:
        print("Baseline error:", e)
    try:
        print("DistilBERT prediction:", CategoryPredictor.predict_distilbert(sample))
    except Exception as e:
        print("DistilBERT error:", e)