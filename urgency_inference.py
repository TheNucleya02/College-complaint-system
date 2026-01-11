
"""
Urgency Prediction Inference Pipeline
Predicts priority level (Low/Medium/High/Urgent) for new complaints
"""

import pickle
import torch
import numpy as np
import pandas as pd
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# ============================================================================
# FEATURE EXTRACTION (For XGBoost)
# ============================================================================

class UrgencyFeatureExtractor:
    """Extract features for urgency prediction"""
    
    def __init__(self, category_encoder=None):
        self.category_encoder = category_encoder
        
        # Keyword weights
        self.urgent_keywords = {
            'urgent': 3.0, 'emergency': 3.0, 'critical': 2.8, 'immediately': 2.8,
            'severe': 2.7, 'dangerous': 2.7, 'unsafe': 2.7, 'broken': 2.6,
            'failed': 2.6, 'cannot': 2.5, 'unable': 2.5, 'impossible': 2.5
        }
        
        self.high_keywords = {
            'important': 2.0, 'concerned': 2.0, 'worried': 2.0, 'frustrated': 1.9,
            'terrible': 1.8, 'awful': 1.8, 'horrible': 1.8, 'constantly': 1.7,
            'repeatedly': 1.7, 'always': 1.7, 'frequently': 1.7, 'serious': 1.6
        }
        
        self.medium_keywords = {
            'problem': 1.0, 'issue': 1.0, 'difficult': 1.0, 'hard': 0.9,
            'challenging': 0.9, 'slow': 0.8, 'limited': 0.8, 'struggle': 0.9
        }
    
    def extract_features(self, text, category=None):
        """Extract features from complaint text"""
        
        text_lower = text.lower()
        
        # Text statistics
        text_length = len(text)
        word_count = len(text.split())
        avg_word_length = text_length / (word_count + 1)
        
        # Keyword counts
        urgent_keywords = sum(1 for word in self.urgent_keywords.keys() 
                            if word in text_lower)
        high_keywords = sum(1 for word in self.high_keywords.keys() 
                           if word in text_lower)
        medium_keywords = sum(1 for word in self.medium_keywords.keys() 
                             if word in text_lower)
        low_keywords = sum(1 for word in ['wish', 'suggest', 'recommend', 'consider'] 
                          if word in text_lower)
        
        # Punctuation features
        exclamation_count = text.count('!')
        question_count = text.count('?')
        caps_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)
        
        # Category encoding
        category_encoded = 0
        if category and self.category_encoder:
            try:
                category_encoded = self.category_encoder.transform([category])[0]
            except:
                category_encoded = 0
        
        features = {
            'text_length': text_length,
            'word_count': word_count,
            'avg_word_length': avg_word_length,
            'urgent_keywords': urgent_keywords,
            'high_keywords': high_keywords,
            'medium_keywords': medium_keywords,
            'low_keywords': low_keywords,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'caps_ratio': caps_ratio,
            'category_encoded': category_encoded
        }
        
        return features

# ============================================================================
# XGBOOST INFERENCE
# ============================================================================

class XGBoostUrgencyPredictor:
    """XGBoost-based urgency prediction"""
    
    def __init__(self, model_path='priority_xgboost_model.pkl'):
        """Load trained XGBoost model"""
        print("[XGBoost] Loading model...")
        
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            # priority_order may have been saved as label->int (from training) or
            # int->label. Normalize to an int->label mapping for inference.
            raw_priority_order = model_data.get('priority_order', {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'})

            if isinstance(raw_priority_order, dict):
                # label -> int (e.g., {'Low':0, 'Medium':1}) -> invert
                if all(isinstance(k, str) for k in raw_priority_order.keys()) and all(isinstance(v, int) for v in raw_priority_order.values()):
                    self.priority_order = {int(v): str(k) for k, v in raw_priority_order.items()}
                # already int -> label
                elif all(isinstance(k, int) for k in raw_priority_order.keys()):
                    self.priority_order = {int(k): str(v) for k, v in raw_priority_order.items()}
                else:
                    # Fallback: try coercing keys to int
                    try:
                        self.priority_order = {int(k): v for k, v in raw_priority_order.items()}
                    except Exception:
                        self.priority_order = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}
            else:
                self.priority_order = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}

            self.feature_extractor = UrgencyFeatureExtractor()
            
            print("✓ XGBoost model loaded successfully")
        except FileNotFoundError:
            print(f"✗ Error: Model file not found at {model_path}")
            raise
    
    def predict(self, text, category=None, return_confidence=True):
        """
        Predict urgency level
        
        Args:
            text: Complaint text
            category: Complaint category (optional)
            return_confidence: Include confidence scores
        
        Returns:
            Dictionary with prediction and confidence
        """
        
        # Extract features
        features = self.feature_extractor.extract_features(text, category)
        
        # Create feature array in correct order
        feature_names = ['text_length', 'word_count', 'avg_word_length',
                        'urgent_keywords', 'high_keywords', 'medium_keywords', 'low_keywords',
                        'exclamation_count', 'question_count', 'caps_ratio', 'category_encoded']
        
        X = np.array([[features[name] for name in feature_names]])
        
        # Predict
        # Ensure prediction is a native Python int to avoid type issues (numpy types)
        prediction = int(self.model.predict(X)[0])
        priority = self.priority_order.get(prediction, 'Unknown')
        
        result = {
            'priority': priority,
            'prediction_id': int(prediction)
        }
        
        if return_confidence:
            # Get probability estimates
            proba = self.model.predict_proba(X)[0]
            # Ensure keys used with priority_order are native ints
            confidences = {self.priority_order.get(int(i), 'Unknown'): float(prob) 
                         for i, prob in enumerate(proba)}
            result['confidence_scores'] = confidences
            result['confidence'] = float(np.max(proba))
        
        return result

# ============================================================================
# DISTILBERT INFERENCE
# ============================================================================

class DistilBertUrgencyPredictor:
    """DistilBERT-based urgency prediction"""
    
    def __init__(self, model_path='./priority_distilbert_model', device=None):
        """Load trained DistilBERT model"""
        print("[DistilBERT] Loading model...")
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        print(f"  Using device: {self.device}")
        
        try:
            self.tokenizer = DistilBertTokenizer.from_pretrained(model_path)
            self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Load priority order
            try:
                with open(f'{model_path}/priority_order.pkl', 'rb') as f:
                    raw_priority_order = pickle.load(f)

                # Normalize to int->label mapping (training may have saved label->int)
                if isinstance(raw_priority_order, dict):
                    if all(isinstance(k, str) for k in raw_priority_order.keys()) and all(isinstance(v, int) for v in raw_priority_order.values()):
                        self.priority_order = {int(v): str(k) for k, v in raw_priority_order.items()}
                    elif all(isinstance(k, int) for k in raw_priority_order.keys()):
                        self.priority_order = {int(k): str(v) for k, v in raw_priority_order.items()}
                    else:
                        try:
                            self.priority_order = {int(k): v for k, v in raw_priority_order.items()}
                        except Exception:
                            self.priority_order = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}
                else:
                    self.priority_order = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}
            except Exception:
                self.priority_order = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}

            print("✓ DistilBERT model loaded successfully")
        except FileNotFoundError as e:
            print(f"✗ Error: Model file not found at {model_path}")
            raise
    
    def predict(self, text, return_confidence=True):
        """
        Predict urgency level using DistilBERT
        
        Args:
            text: Complaint text
            return_confidence: Include confidence scores
        
        Returns:
            Dictionary with prediction and confidence
        """
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # Move to device
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=1)
            # .item() returns a Python scalar but ensure int type explicitly
            prediction = int(torch.argmax(logits, dim=1).item())
        
        priority = self.priority_order.get(prediction, 'Unknown')
        
        result = {
            'priority': priority,
            'prediction_id': int(prediction)
        }
        
        if return_confidence:
            proba = probabilities[0].cpu().numpy()
            # Cast enumerated indices to int before using them as dict keys
            confidences = {self.priority_order.get(int(i), 'Unknown'): float(prob) 
                         for i, prob in enumerate(proba)}
            result['confidence_scores'] = confidences
            result['confidence'] = float(np.max(proba))
        
        return result
        
        return result

# ============================================================================
# ENSEMBLE PREDICTOR
# ============================================================================

class EnsembleUrgencyPredictor:
    """Combine predictions from both models"""
    
    def __init__(self, xgboost_path='priority_xgboost_model.pkl',
                 distilbert_path='./priority_distilbert_model'):
        """Initialize both models"""
        print("=" * 80)
        print("INITIALIZING ENSEMBLE URGENCY PREDICTOR")
        print("=" * 80)
        
        self.xgboost_predictor = XGBoostUrgencyPredictor(xgboost_path)
        print()
        self.distilbert_predictor = DistilBertUrgencyPredictor(distilbert_path)
        
        print("\n✓ Ensemble predictor ready!")
    
    def predict(self, text, category=None, method='ensemble'):
        """
        Predict urgency with optional ensemble
        
        Args:
            text: Complaint text
            category: Complaint category (optional)
            method: 'xgboost', 'distilbert', or 'ensemble'
        
        Returns:
            Prediction results
        """
        # Normalize method input and provide sensible default
        method = (method or 'ensemble').lower()
        
        if method == 'xgboost':
            return self.xgboost_predictor.predict(text, category, return_confidence=True)
        
        elif method == 'distilbert':
            return self.distilbert_predictor.predict(text, return_confidence=True)
        
        elif method in ('ensemble', 'both', 'all'):
            # Get predictions from both models
            xgb_pred = self.xgboost_predictor.predict(text, category, return_confidence=True)
            bert_pred = self.distilbert_predictor.predict(text, return_confidence=True)
            
            # If one model failed (returned None), fall back to the other model's prediction
            if xgb_pred is None and bert_pred is None:
                return {
                    'priority': 'Unknown',
                    'xgboost_prediction': None,
                    'distilbert_prediction': None,
                    'xgboost_confidence': 0.0,
                    'distilbert_confidence': 0.0,
                    'ensemble_confidence': 0.0,
                    'ensemble_scores': {},
                    'method': 'ensemble'
                }
            if xgb_pred is None:
                return {
                    'priority': bert_pred.get('priority', 'Unknown'),
                    'xgboost_prediction': None,
                    'distilbert_prediction': bert_pred.get('priority', 'Unknown'),
                    'xgboost_confidence': 0.0,
                    'distilbert_confidence': bert_pred.get('confidence', 0.0),
                    'ensemble_confidence': bert_pred.get('confidence', 0.0),
                    'ensemble_scores': bert_pred.get('confidence_scores', {}),
                    'method': 'distilbert_fallback'
                }
            if bert_pred is None:
                return {
                    'priority': xgb_pred.get('priority', 'Unknown'),
                    'xgboost_prediction': xgb_pred.get('priority', 'Unknown'),
                    'distilbert_prediction': None,
                    'xgboost_confidence': xgb_pred.get('confidence', 0.0),
                    'distilbert_confidence': 0.0,
                    'ensemble_confidence': xgb_pred.get('confidence', 0.0),
                    'ensemble_scores': xgb_pred.get('confidence_scores', {}),
                    'method': 'xgboost_fallback'
                }
            
            # Ensure we have confidence score dicts and use safe defaults
            xgb_scores = xgb_pred.get('confidence_scores', {})
            bert_scores = bert_pred.get('confidence_scores', {})
            
            # Build a union of priorities to average over
            all_priorities = set(xgb_scores.keys()) | set(bert_scores.keys())
            if not all_priorities:
                # If no score keys are present, fallback to combining top predictions
                final_priority = xgb_pred.get('priority') or bert_pred.get('priority') or 'Unknown'
                ensemble_scores = {}
            else:
                # Average scores for each priority level (use 0.0 if missing)
                ensemble_scores = {
                    priority: (float(xgb_scores.get(priority, 0.0)) + float(bert_scores.get(priority, 0.0))) / 2.0
                    for priority in all_priorities
                }
                # Get final prediction
                final_priority = max(ensemble_scores.items(), key=lambda x: x[1])[0]
            
            return {
                'priority': final_priority,
                'xgboost_prediction': xgb_pred.get('priority'),
                'distilbert_prediction': bert_pred.get('priority'),
                'xgboost_confidence': float(xgb_pred.get('confidence', 0.0)),
                'distilbert_confidence': float(bert_pred.get('confidence', 0.0)),
                'ensemble_confidence': max(ensemble_scores.values()) if ensemble_scores else 0.0,
                'ensemble_scores': ensemble_scores,
                'method': 'ensemble'
            }
        else:
            # Unknown method -> be explicit instead of returning None
            raise ValueError(f"Unknown prediction method: {method!r}. Valid options are 'xgboost', 'distilbert', or 'ensemble'.")

# ============================================================================
# BATCH INFERENCE
# ============================================================================

def batch_predict(predictor, complaints_df, text_column='Description of the Complaint',
                 category_column='Category', method='ensemble'):
    """
    Predict urgency for batch of complaints
    
    Args:
        predictor: Ensemble predictor instance
        complaints_df: DataFrame with complaints
        text_column: Name of text column
        category_column: Name of category column (optional)
        method: Prediction method
    
    Returns:
        DataFrame with predictions
    """
    
    print(f"\n[Batch Inference] Processing {len(complaints_df)} complaints...")
    
    predictions = []
    confidences = []
    
    for idx, row in complaints_df.iterrows():
        text = row[text_column]
        category = row.get(category_column) if category_column else None
        
        result = predictor.predict(text, category, method=method)
        predictions.append(result['priority'])
        confidences.append(result.get('confidence', 
                                     result.get('ensemble_confidence', 0)))
        
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(complaints_df)} complaints")
    
    # Add predictions to dataframe
    complaints_df['predicted_priority'] = predictions
    complaints_df['confidence'] = confidences
    
    print(f"✓ Batch inference complete!")
    
    # Summary
    print("\n--- Prediction Summary ---")
    print(complaints_df['predicted_priority'].value_counts().sort_index())
    print(f"\nAverage Confidence: {np.mean(confidences):.2%}")
    
    return complaints_df

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("\n")
    
    # Initialize ensemble predictor
    predictor = EnsembleUrgencyPredictor()
    
    print("\n" + "=" * 80)
    print("EXAMPLE PREDICTIONS")
    print("=" * 80)
    
    # Test examples
    test_complaints = [
        ("WiFi barely works, I can't attend my online class!", "WiFi"),
        ("It would be nice if the library had more books", "Library"),
        ("The heating is completely broken and rooms are freezing!", "Housing and travelling"),
        ("Minor issue with the cafeteria menu", "Food and canteen"),
        ("EMERGENCY: The water supply is completely non-functional!", "Water supply"),
    ]
    
    for text, category in test_complaints:
        print(f"\nComplaint: {text}")
        print(f"Category: {category}")
        
        # Get ensemble prediction
        result = predictor.predict(text, category, method='ensemble')
        
        print(f"Predicted Priority: {result['priority']}")
        print(f"  XGBoost: {result['xgboost_prediction']} "
              f"({result['xgboost_confidence']:.1%})")
        print(f"  DistilBERT: {result['distilbert_prediction']} "
              f"({result['distilbert_confidence']:.1%})")
        print(f"Ensemble Confidence: {result['ensemble_confidence']:.1%}")
        print(f"Scores: {result['ensemble_scores']}")
    
    print("\n" + "=" * 80)
    print("✓ Inference pipeline ready for use!")
    print("=" * 80)


# %%
# Quick local test for priority_order normalization logic
# This doesn't load models or transformers; it only exercises the mapping normalization used in predictors.

def normalize_priority_order(raw_priority_order):
    if isinstance(raw_priority_order, dict):
        if all(isinstance(k, str) for k in raw_priority_order.keys()) and all(isinstance(v, int) for v in raw_priority_order.values()):
            return {int(v): str(k) for k, v in raw_priority_order.items()}
        elif all(isinstance(k, int) for k in raw_priority_order.keys()):
            return {int(k): str(v) for k, v in raw_priority_order.items()}
        else:
            try:
                return {int(k): v for k, v in raw_priority_order.items()}
            except Exception:
                return {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}
    else:
        return {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'}

# Test cases
cases = [
    {'Low': 0, 'Medium': 1, 'High': 2, 'Urgent': 3},  # label->int
    {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Urgent'},  # int->label
    {'0': 'Low', '1': 'Medium'},                       # string keys
    None
]

for c in cases:
    print('Input:', c)
    print('Normalized:', normalize_priority_order(c))
    print('---')


# %%

predictor = XGBoostUrgencyPredictor()
result = predictor.predict("There is no water supply in the bathroom. You need to fix it immediately", category="Water supply")
print(result)

# %%

predictor = DistilBertUrgencyPredictor()
result = predictor.predict("DOOR is broken.the situation is very critical!")
print(result)

# %%
predictor = EnsembleUrgencyPredictor()
result = predictor.predict("Window broken. Very urgent", category="HOUSING", method='ensemble')
print(result)





