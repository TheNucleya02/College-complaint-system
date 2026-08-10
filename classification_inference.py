import pickle
import re
import string
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

def preprocess_text(text):
    """Clean and normalize text"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters but keep spaces
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    
    return text

def predict_baseline(text):
    """Predict using baseline model with cached loading"""
    # Load model (cached)
    if not hasattr(predict_baseline, "model"):
        with open('baseline_model.pkl', 'rb') as f:
            saved_data = pickle.load(f)
        predict_baseline.vectorizer = saved_data['vectorizer']
        predict_baseline.model = saved_data['model']
        predict_baseline.label_encoder = saved_data['label_encoder']
    
    vectorizer = predict_baseline.vectorizer
    model = predict_baseline.model
    label_encoder = predict_baseline.label_encoder
    
    # Preprocess and predict
    cleaned_text = preprocess_text(text)
    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_tfidf)[0]
    category = label_encoder.inverse_transform([prediction])[0]
    
    return category

def predict_distilbert(text):
    """Predict using DistilBERT model with cached loading"""
    # Load model (cached)
    if not hasattr(predict_distilbert, "model"):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        predict_distilbert.model = DistilBertForSequenceClassification.from_pretrained(
            './distilbert_classifier'
        ).to(device)
        predict_distilbert.tokenizer = DistilBertTokenizer.from_pretrained('./distilbert_classifier')
        with open('./distilbert_classifier/label_encoder.pkl', 'rb') as f:
            predict_distilbert.label_encoder = pickle.load(f)
        predict_distilbert.device = device
    model = predict_distilbert.model
    tokenizer = predict_distilbert.tokenizer
    label_encoder = predict_distilbert.label_encoder
    device = predict_distilbert.device
    
    # Preprocess and predict
    model.eval()
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()
    
    category = label_encoder.inverse_transform([prediction])[0]
    
    return category

# Example usage:
complaint_text = "No tap water supply"
print(f"Baseline prediction: {predict_baseline(complaint_text)}")
print(f"DistilBERT prediction: {predict_distilbert(complaint_text)}")