from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

# ML imports
import os
import re
import json
import math

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
    import torch
except Exception:
    # If transformers isn't installed, the app will still start but model loading will fail until installed
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    TextClassificationPipeline = None
    torch = None

try:                        
    import xgboost as xgb
    import numpy as np
except Exception:
    xgb = None
    np = None

# -------------------------
# Configuration
# -------------------------
MODEL_DIR = os.getenv("MODEL_DIR", "models")
CLASSIFIER_DIR = os.path.join(MODEL_DIR, "distilbert_classifier")
BASELINE_PATH = os.path.join(MODEL_DIR, "baseline_model.pkl")
URGENCY_XGB_PATH = os.path.join(MODEL_DIR, "priority_xgboost_model.pkl")
URGENCY_DISTILBERT_DIR = os.path.join(MODEL_DIR, "priority_distilbert_model")

# Keywords used by the training pipeline you shared. Keep these lists synced with training.
URGENT_KEYWORDS = ['urgent', 'emergency', 'immediately', 'critical', 'severe', 
                   'serious', 'dangerous', 'unsafe', 'broken', 'failed']
HIGH_KEYWORDS = ['important', 'concerning', 'worried', 'frustrated', 'terrible',
                 'awful', 'horrible', 'constant', 'repeatedly', 'always']
MEDIUM_KEYWORDS = ['problem', 'issue', 'difficult', 'hard', 'challenging',
                   'inconvenient', 'annoying', 'slow', 'limited']
LOW_KEYWORDS = ['would like', 'wish', 'prefer', 'suggestion', 'recommend',
                'could', 'might', 'consider', 'maybe']


# -------------------------
# App & CORS
# -------------------------
app = FastAPI(
title="College Complaint Prediction API",
description="Classification + Urgency prediction endpoints for college complaint system",
version="0.1"
)

app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)

# -------------------------
# Pydantic Schemas
# -------------------------
class Complaint(BaseModel):
    complaint_id: Optional[int] = Field(None, description="Optional complaint id")
    text: str = Field(..., description="The complaint text")
    metadata: Optional[Dict[str, Any]] = Field({}, description="Optional metadata: location, student_year, previous_reports_count, category_hint, etc.")

class CategoryPrediction(BaseModel):
    category: str
    confidence: float
    explanation: Optional[Dict[str, float]] = None

class UrgencyPrediction(BaseModel):
    urgency: str
    confidence: float
    score: float
    features: Optional[Dict[str, Any]] = None

class CombinedPrediction(BaseModel):
    category: CategoryPrediction
    urgency: UrgencyPrediction

# -------------------------
# Helper functions (feature engineering similar to your pipeline)
# -------------------------

RE_WORD = re.compile(r"\w+")

def simple_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[\n\t]+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_keyword_set(text: str, keywords: List[str]) -> int:
    text_l = text.lower()
    return sum(1 for kw in keywords if kw in text_l)


def compute_urgency_features(text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    clean = simple_clean(text)
    word_count = len(RE_WORD.findall(clean))
    urgent_k = count_keyword_set(clean, URGENT_KEYWORDS)
    high_k = count_keyword_set(clean, HIGH_KEYWORDS)
    medium_k = count_keyword_set(clean, MEDIUM_KEYWORDS)
    low_k = count_keyword_set(clean, LOW_KEYWORDS)
    text_length = len(clean)
    exclamation_count = clean.count('!')
    question_count = clean.count('?')
    caps_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)

    # category encoded fallback
    category_hint = metadata.get("category_hint") if metadata else None
    category_encoded = -1
    if category_hint is not None:
        try:
            # If your label map differs, change this mapping
            LABEL_MAP = {
                "Academic support": 0,
                "Athletics & sports": 1,
                "Electricity": 2,
                "Food and canteen": 3,
                "Health and wellbeing support": 4,
                "Housing and travelling": 5,
                "Library": 6,
                "Water supply": 7,
                "WiFi": 8
            }
            category_encoded = LABEL_MAP.get(category_hint, -1)
        except Exception:
            category_encoded = -1

    prev_reports = int(metadata.get("previous_reports_count", 0)) if metadata else 0

    features = {
        "text_length": text_length,
        "word_count": word_count,
        "avg_word_length": (text_length / (word_count + 1)),
        "urgent_keywords": urgent_k,
        "high_keywords": high_k,
        "medium_keywords": medium_k,
        "low_keywords": low_k,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "caps_ratio": caps_ratio,
        "category_encoded": category_encoded,
        # previous_reports is sometimes useful but it wasn't used in training notebooks;
        # keep in features in case you retrain with it in future.
        "previous_reports": prev_reports,
    }
    return features

# -------------------------
# Model loader singletons
# -------------------------

class ModelStore:
    classifier_pipeline = None
    classifier_labels = None
    urgency_xgb = None
    urgency_xgb_feature_names = None
    baseline_model = None
    baseline_vectorizer = None
    baseline_label_encoder = None
    classifier_label_encoder = None


MODEL = ModelStore()


def load_classifier_model(model_dir: str = CLASSIFIER_DIR):
    if MODEL.classifier_pipeline is not None:
        return MODEL.classifier_pipeline
    if AutoTokenizer is None:
        raise RuntimeError("transformers package not available; install via requirements.txt")

    # Try to load a transformers sequence classification model
    if not os.path.isdir(model_dir):
        alt = os.path.join(os.getcwd(), 'distilbert_classifier')
        if os.path.isdir(alt):
            model_dir = alt
        else:
            raise RuntimeError(f"Classifier model directory not found at {model_dir}. Please place saved transformer model there.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    labels = model.config.id2label if hasattr(model.config, "id2label") else None

    # build pipeline (use GPU if available)
    device_id = 0 if (torch is not None and torch.cuda.is_available()) else -1
    pipeline = TextClassificationPipeline(model=model, tokenizer=tokenizer, return_all_scores=True, device=device_id)
    MODEL.classifier_pipeline = pipeline
    MODEL.classifier_labels = labels
    # Try to load label encoder (saved by training notebook) if present in the model folder
    try:
        # Try model_dir first, then fallback to root distilbert_classifier
        le_path = os.path.join(model_dir, "label_encoder.pkl")
        if os.path.exists(le_path):
            import pickle
            with open(le_path, "rb") as f:
                MODEL.classifier_label_encoder = pickle.load(f)
        else:
            alt = os.path.join(os.getcwd(), 'distilbert_classifier', 'label_encoder.pkl')
            if os.path.exists(alt):
                import pickle
                with open(alt, 'rb') as f:
                    MODEL.classifier_label_encoder = pickle.load(f)
    except Exception:
        MODEL.classifier_label_encoder = None
    return pipeline


def load_urgency_xgb(model_path: str = URGENCY_XGB_PATH):
    if MODEL.urgency_xgb is not None:
        return MODEL.urgency_xgb
    if xgb is None:
        raise RuntimeError("xgboost package not available; install via requirements.txt")
    if not os.path.exists(model_path):
        alt = os.path.join(os.getcwd(), 'priority_xgboost_model.pkl')
        if os.path.exists(alt):
            model_path = alt
        else:
            raise RuntimeError(f"XGBoost model not found at {model_path} or {alt}")
    # Support both: pickle-saved sklearn XGBClassifier or native Booster saved by xgb
    try:
        import pickle
        with open(model_path, "rb") as f:
            loaded = pickle.load(f)
    except Exception:
        loaded = None

    if isinstance(loaded, dict) and 'model' in loaded:
        model = loaded['model']
        # allow saved xgb models via sklearn API
    elif isinstance(loaded, xgb.core.Booster) or (loaded is not None and hasattr(loaded, 'predict')):
        model = loaded
    else:
        # Try load as raw booster file
        booster = xgb.Booster()
        booster.load_model(model_path)
        model = booster

    MODEL.urgency_xgb = model
    # specify feature names used during training (must match the notebooks' pipeline)
    MODEL.urgency_xgb_feature_names = [
        'text_length', 'word_count', 'avg_word_length',
        'urgent_keywords', 'high_keywords', 'medium_keywords', 'low_keywords',
        'exclamation_count', 'question_count', 'caps_ratio', 'category_encoded'
    ]
    return MODEL.urgency_xgb


def load_priority_distilbert_model(model_dir: str = URGENCY_DISTILBERT_DIR):
    """Load a DistilBERT model for priority if present in priority_distilbert_model folder."""
    if not os.path.isdir(model_dir):
        raise RuntimeError(f"Priority DistilBERT dir not found at {model_dir}")
    if AutoTokenizer is None:
        raise RuntimeError("transformers package is required for DistilBERT models")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    # try to load priority_order mapping saved by training
    priority_order = None
    try:
        import pickle
        p = os.path.join(model_dir, 'priority_order.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as f:
                priority_order = pickle.load(f)
    except Exception:
        priority_order = None
    return tokenizer, model, priority_order


def load_baseline_model(path: str = BASELINE_PATH):
    if MODEL.baseline_model is not None:
        return MODEL.baseline_model
    if not os.path.exists(path):
        alt = os.path.join(os.getcwd(), 'baseline_model.pkl')
        if os.path.exists(alt):
            path = alt
        else:
            raise RuntimeError(f"Baseline model not found at {path} or {alt}")
    import pickle
    with open(path, 'rb') as f:
        data = pickle.load(f)
    # Notebook saved a dict {'vectorizer', 'model', 'label_encoder'}
    MODEL.baseline_vectorizer = data.get('vectorizer')
    MODEL.baseline_model = data.get('model')
    MODEL.baseline_label_encoder = data.get('label_encoder')
    return MODEL.baseline_model

# -------------------------
# Prediction utils
# -------------------------

def _map_label_from_pipeline_label(pipeline_label: str) -> Optional[str]:
    """Map a pipeline label like 'LABEL_0' or '0' to the original category name if available.
    Otherwise return pipeline_label unchanged."""
    # If id2label exists
    try:
        if MODEL.classifier_labels:
            # model.config.id2label is a dict mapping string index to label
            # keys can be ints or strings; normalize
            # pipeline_label may already be the human readable label; if so return.
            # If pipeline_label matches a mapping value, return
            if pipeline_label in MODEL.classifier_labels.values():
                return pipeline_label
            # pipeline label might be 'LABEL_0' or '0'
            try:
                # extract integer
                idx = int(''.join(ch for ch in pipeline_label if ch.isdigit()))
                return MODEL.classifier_labels.get(idx) or MODEL.classifier_labels.get(str(idx))
            except Exception:
                pass
    except Exception:
        pass
    # If label encoder present
    if MODEL.classifier_label_encoder is not None:
        try:
            if pipeline_label.startswith('LABEL'):
                idx = int(''.join(ch for ch in pipeline_label if ch.isdigit()))
                return MODEL.classifier_label_encoder.classes_[idx]
            try:
                idx = int(pipeline_label)
                return MODEL.classifier_label_encoder.classes_[idx]
            except Exception:
                pass
        except Exception:
            pass
    return pipeline_label


def predict_category(text: str, model_type: str = "distilbert") -> CategoryPrediction:
    """Predict complaint category using either DistilBERT or baseline model."""
    if model_type == "baseline":
        model = load_baseline_model()
        if MODEL.baseline_vectorizer is None or MODEL.baseline_model is None:
            raise RuntimeError("Baseline model or vectorizer not loaded")
        X = MODEL.baseline_vectorizer.transform([text])
        # If model supports predict_proba
        if hasattr(MODEL.baseline_model, 'predict_proba'):
            probs = MODEL.baseline_model.predict_proba(X)[0]
            idx = int(np.argmax(probs))
            label = MODEL.baseline_label_encoder.inverse_transform([idx])[0] if MODEL.baseline_label_encoder is not None else str(idx)
            conf = float(probs[idx])
            # build top five explanation
            topk = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:5]
            explanation = {MODEL.baseline_label_encoder.inverse_transform([i])[0] if MODEL.baseline_label_encoder is not None else str(i): float(s) for i, s in topk}
            return CategoryPrediction(category=label, confidence=conf, explanation=explanation)
        else:
            idx = int(MODEL.baseline_model.predict(X)[0])
            label = MODEL.baseline_label_encoder.inverse_transform([idx])[0] if MODEL.baseline_label_encoder is not None else str(idx)
            return CategoryPrediction(category=label, confidence=1.0)

    pipeline = load_classifier_model()
    preds = pipeline(text)
    # preds is a list of dicts with scores for each label
    # transform to {label: score}
    scores = {p["label"]: p["score"] for p in preds[0]}
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    label, conf = sorted_scores[0]
    # map pipeline label to human readable if needed (try label encoder directly)
    mapped_label = label
    try:
        if label.startswith('LABEL') and MODEL.classifier_label_encoder is not None:
            idx = int(''.join(ch for ch in label if ch.isdigit()))
            mapped_label = MODEL.classifier_label_encoder.classes_[idx]
        elif MODEL.classifier_labels is not None:
            # handle id2label mapping
            try:
                idx = int(''.join(ch for ch in label if ch.isdigit()))
                mapped_label = MODEL.classifier_labels.get(idx) or MODEL.classifier_labels.get(str(idx)) or label
            except Exception:
                mapped_label = label
    except Exception:
        mapped_label = label
    # Convert explanation keys to human-readable names if possible
    explanation = {}
    for k, v in sorted_scores[:5]:
        try:
            if k.startswith('LABEL') and MODEL.classifier_label_encoder is not None:
                idx = int(''.join(ch for ch in k if ch.isdigit()))
                hk = MODEL.classifier_label_encoder.classes_[idx]
            else:
                # if id2label mapping exists
                if MODEL.classifier_labels is not None:
                    try:
                        idx = int(''.join(ch for ch in k if ch.isdigit()))
                        hk = MODEL.classifier_labels.get(idx) or MODEL.classifier_labels.get(str(idx)) or k
                    except Exception:
                        hk = k
                else:
                    hk = k
        except Exception:
            hk = k
        explanation[hk] = float(v)
    return CategoryPrediction(category=mapped_label or label, confidence=float(conf), explanation=explanation)


def predict_urgency_xgb(text: str, metadata: Dict[str, Any]) -> UrgencyPrediction:
    booster = load_urgency_xgb()
    # ensure we have numpy available in function scope
    try:
        import numpy as _np
    except Exception:
        _np = None
    feats = compute_urgency_features(text, metadata)
    # ensure ordering
    names = MODEL.urgency_xgb_feature_names
    _np = np if np is not None else _np
    if _np is None:
        raise RuntimeError('numpy is required to run xgboost predictions')
    arr = _np.array([feats.get(n, 0) for n in names], dtype=float).reshape(1, -1)
    # handle sklearn wrapper vs Booster
    try:
        if hasattr(booster, 'predict_proba'):
            probs = booster.predict_proba(arr)
            raw = probs
            is_proba = True
        else:
            dmat = xgb.DMatrix(arr, feature_names=names)
            raw = booster.predict(dmat)
            is_proba = False
    except Exception:
        # fallback to Booster predict
        dmat = xgb.DMatrix(arr, feature_names=names)
        raw = booster.predict(dmat)
        is_proba = False
    # raw could be shape (1,4) or (1,) for single output regressor
    # raw can be shape (n_classes,) or (1,n_classes) or (1,) if reg. Try to normalize.
    raw = _np.array(raw)
    if raw.ndim == 1:
        # regression or single class
        score = float(raw[0])
        # map to nearest class
        classes = [0,1,2,3]
        nearest = min(classes, key=lambda c: abs(c - score))
        mapping = {0: "Low", 1: "Medium", 2: "High", 3: "Urgent"}
        return UrgencyPrediction(urgency=mapping[nearest], confidence=0.5, score=score, features=feats)
    else:
        probs = raw[0] if is_proba else raw[0]
        idx = int(_np.argmax(probs))
        mapping = {0: "Low", 1: "Medium", 2: "High", 3: "Urgent"}
        return UrgencyPrediction(urgency=mapping[idx], confidence=float(probs[idx]), score=float(idx), features=feats)


def predict_urgency_distilbert(text: str) -> UrgencyPrediction:
    tokenizer, model, priority_order = load_priority_distilbert_model()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if torch else None
    model = model.to(device) if device else model
    enc = tokenizer([text], truncation=True, padding=True, max_length=128, return_tensors='pt')
    input_ids = enc['input_ids'].to(device) if device else enc['input_ids']
    att = enc['attention_mask'].to(device) if device else enc['attention_mask']
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=att)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    try:
        import numpy as _np
    except Exception:
        _np = None
    idx = int(probs.argmax() if hasattr(probs, 'argmax') else (_np.argmax(probs) if _np is not None else 0))
    # Map idx via priority_order if present
    if priority_order and isinstance(priority_order, dict):
        inv = {v: k for k, v in priority_order.items()} if isinstance(priority_order, dict) else None
        label = inv.get(idx) if inv else None
        if label is None:
            label = ['Low', 'Medium', 'High', 'Urgent'][idx]
    else:
        label = ['Low', 'Medium', 'High', 'Urgent'][idx]
    return UrgencyPrediction(urgency=label, confidence=float(probs[idx]), score=float(idx), features={})

# -------------------------
# Endpoints
# -------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/category", response_model=CategoryPrediction)
def api_predict_category(payload: Complaint, model: str = "distilbert"):
    try:
        return predict_category(payload.text, model_type=model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/urgency", response_model=UrgencyPrediction)
def api_predict_urgency(payload: Complaint, model: str = "xgb"):
    """model: 'xgb' or 'distilbert' (if you have an urgency transformer)
    """
    try:
        if model == "xgb":
            return predict_urgency_xgb(payload.text, payload.metadata or {})
        elif model == "distilbert":
            return predict_urgency_distilbert(payload.text)
        else:
            raise HTTPException(status_code=400, detail="Unknown model for urgency. Use 'xgb' or 'distilbert'.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/both", response_model=CombinedPrediction)
def api_predict_both(payload: Complaint, urgency_model: str = "xgb", class_model: str = "distilbert"):
    try:
        cat = predict_category(payload.text, model_type=class_model)
        urg = api_predict_urgency(payload, model=urgency_model)
        return CombinedPrediction(category=cat, urgency=urg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------
# Requirements (copy to requirements.txt)
# -------------------------
# NOTE: Requirements are defined in the top-level requirements.txt; this constant is now deprecated.


