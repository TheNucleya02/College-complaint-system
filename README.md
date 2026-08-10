# 🎓 College Complaint System — ML Classification Platform

> **A learning-first project** that walks through the entire ML lifecycle — from messy real-world data to a production-ready NLP API — with transparent reasoning at every step.

---

## 📌 The Problem This Solves

Every college has a complaint/grievance portal. Most of them work like this:

1. Student submits a complaint as free-form text.
2. An admin reads it manually.
3. Admin decides what department it belongs to, and whether it's urgent.
4. Complaint gets forwarded — sometimes days later.

**This is broken.** Admins are overwhelmed. High-priority complaints (broken electricity in a hostel, safety hazards, medical emergencies) get buried under low-priority ones (slow WiFi, mess food quality). Students lose trust in the system because nothing seems to happen.

### What this system does instead

```
Student types a complaint
        ↓
NLP model reads it in ~50ms
        ↓
┌─────────────────────────────────────┐
│  Category: "Hostel Infrastructure"  │
│  Priority: "Urgent 🔴"              │
│  Confidence: 94.2%                  │
└─────────────────────────────────────┘
        ↓
Routed immediately to the right department,
flagged for same-day resolution
```

**Real impact:**
- ⏱️ Triage time: from **hours → milliseconds**
- 🎯 Routing accuracy: eliminates mis-routing to wrong departments
- 🔥 Priority blindness: urgent complaints surface immediately, not after 3 days
- 📊 Admin dashboard: data-driven patterns emerge (which hostel? which time of year? which category spikes?)

---

## 🧠 Why I Built It This Way — The "Why" Behind Every Choice

### Why NLP and not a simple dropdown form?

A dropdown forces students to self-categorize. They won't. They'll pick "Other" or the wrong category. Free-text is what they naturally write — **the model should do the cognitive work, not the user**.

### Why DistilBERT and not just keyword matching?

Keyword matching fails on paraphrases. Consider:
- `"The water supply has been cut off for 3 days"` → Hostel Infrastructure ✅
- `"We haven't had running water since Monday"` → ??? (keyword approach fails)

DistilBERT understands **semantic meaning**, not just surface-level keywords. It was trained on billions of sentences and understands that "running water" and "water supply" refer to the same concept.

But DistilBERT is overkill if you start with clean, simple data. That's why we start with a TF-IDF + Logistic Regression **baseline first** — to establish a floor and prove the transformer actually adds value.

### Why XGBoost for priority and not another transformer?

Priority prediction is a **different problem**. It's less about semantic understanding and more about signals:
- How many urgent keywords appear?
- What's the sentiment intensity?
- How long is the complaint? (longer = more frustrated = possibly higher priority)
- Does it contain location entities? (infrastructure complaints need location context)

These are **structured features** that tree-based models like XGBoost handle better than transformers. Transformers need large amounts of data to generalize; XGBoost is sample-efficient and interpretable via SHAP.

### Why synthetic data?

We don't have access to real student complaint data (privacy concerns, data availability). Synthetic data is a pragmatic starting point — but the key lesson here is **the data must be realistic**. Template-generated data with ~10 sentence patterns per category is useless; a model trained on it learns to match templates, not understand language.

The v2 data pipeline uses LLM-augmented generation + back-translation + noise injection to simulate real-world variance.

---

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    Student Input                         │
│              (free-text complaint)                       │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  FastAPI Backend                         │
│                  POST /predict/both                      │
└──────────┬──────────────────────────┬───────────────────┘
           │                          │
           ▼                          ▼
┌──────────────────────┐   ┌──────────────────────────────┐
│  Classification      │   │  Priority Prediction          │
│  DistilBERT          │   │  XGBoost + Feature Eng.       │
│  (fine-tuned)        │   │  + SHAP Explainability        │
│                      │   │                               │
│  9 categories:       │   │  4 levels:                    │
│  • Hostel            │   │  🔴 Urgent                    │
│  • Academics         │   │  🟠 High                      │
│  • Administration    │   │  🟡 Medium                    │
│  • Library           │   │  🟢 Low                       │
│  • Cafeteria         │   │                               │
│  • Sports            │   └──────────────────────────────┘
│  • Transportation    │
│  • IT/Tech           │
│  • Safety & Security │
└──────────────────────┘
           │                          │
           └──────────┬───────────────┘
                      ▼
┌─────────────────────────────────────────────────────────┐
│              Structured JSON Response                    │
│  { category, priority, confidence, explanation }        │
└─────────────────────────────────────────────────────────┘
```

---

## 🔬 Model Comparison — Understanding the Tradeoffs

This project is deliberately designed to compare multiple approaches, not just ship the best one. Here's why each model exists:

| Model | Type | Why It's Here | Expected F1 |
|-------|------|---------------|-------------|
| **Naive Bayes + TF-IDF** | Classical | Fastest possible baseline. If this gets 90%, you don't need transformers. Shows Bayes' theorem applied to text. | ~85–90% |
| **SVM + TF-IDF** | Classical | Often outperforms Logistic Regression on text because it maximizes margin between classes, not just likelihood. | ~90–94% |
| **Logistic Regression + TF-IDF** | Classical | Most interpretable baseline. Coefficient weights directly show which words matter per category. | ~88–93% |
| **Random Forest + TF-IDF** | Ensemble | Shows ensemble thinking for text. Slower than SVM, less interpretable. Usually not the best choice for NLP. | ~85–90% |
| **BiLSTM + GloVe** | Deep Learning (Sequential) | Pre-transformer approach. Shows understanding of sequence modeling and word embeddings. Historical context matters. | ~91–95% |
| **DistilBERT** | Transformer | 40% smaller and 60% faster than BERT, retaining 97% of its performance. The sweet spot for production. | ~97–99% |
| **BERT-base** | Transformer | The "full" model. Quantifies the distillation cost: how much do you lose going from 440MB to 267MB? | ~98–99% |

### The Accuracy-Efficiency Pareto Curve

```
F1
99% │                          ● BERT-base
    │                    ● DistilBERT (ONNX)
97% │               ● DistilBERT (FP32)
    │
95% │         ● BiLSTM+GloVe
    │
92% │    ● SVM    ● LogReg
    │
88% │  ● Naive Bayes   ● Random Forest
    │
    └──────────────────────────────────────────
       1ms      10ms      50ms    100ms   Inference time
```

**The takeaway**: DistilBERT-ONNX-INT8 (~70MB, ~25ms, ~97% F1) is the production winner. But you can only say that *after* measuring all the alternatives.

---

## 📖 Technical Glossary — Terms Explained Simply

### Transformers and BERT

**BERT** (Bidirectional Encoder Representations from Transformers) is a neural network that reads text in both directions simultaneously (left-to-right and right-to-left). This bidirectionality lets it understand context: the word "bank" means something different in "river bank" vs "bank account."

**DistilBERT** is BERT's smaller sibling, created via **knowledge distillation** — a technique where a smaller "student" model learns to mimic a larger "teacher" model's output probabilities (not just final labels). Result: 40% fewer parameters, 60% faster, 97% of BERT's accuracy.

**Fine-tuning** means taking a pre-trained model (trained on billions of words from the internet) and training it further on your specific task. It's like hiring an expert English speaker and teaching them college-specific jargon — much faster than training from scratch.

**[CLS] Token** is a special token prepended to every input sequence. After passing through all transformer layers, the [CLS] token's representation summarizes the entire sentence — this is what we feed to the classification head.

**Attention Mechanism** lets the model "attend" to relevant parts of the input when processing each word. For the complaint *"The WiFi in Block C has been down for a week"*, attention might focus on "WiFi", "down", and "week" when predicting priority.

---

### TF-IDF

**TF-IDF** (Term Frequency - Inverse Document Frequency) is a numerical statistic that reflects how important a word is to a document relative to a collection of documents.

- **TF** (Term Frequency): How often does "broken" appear in this complaint?
- **IDF** (Inverse Document Frequency): How rare is "broken" across all complaints? (Common words like "the" get penalized)

A word like "electricity" appearing in a complaint about hostel infrastructure is more informative than "the" — TF-IDF captures this automatically.

---

### XGBoost and Tree-Based Models

**Decision Trees** split data by asking yes/no questions about features: *"Is urgent_keyword_count > 3?"* → Yes → *"Is sentiment_score < -0.5?"* → ...

**Random Forest** trains hundreds of decision trees on random subsets of data and features, then averages their predictions. Reduces overfitting through ensemble diversity.

**XGBoost** (eXtreme Gradient Boosting) builds trees **sequentially**, where each new tree corrects the errors of the previous ones. It's one of the most powerful algorithms for structured/tabular features and dominates Kaggle competitions.

**SHAP** (SHapley Additive exPlanations) comes from game theory (Shapley values). It answers: *"How much did each feature contribute to this specific prediction?"* For a complaint flagged as "Urgent", SHAP tells you: *"urgent_keyword_count (+1.8), sentiment_score (-0.9), complaint_length (+0.4)"*. This makes the model explainable to non-technical stakeholders.

---

### Evaluation Metrics

**Accuracy** = (correct predictions) / (total predictions). Misleading on imbalanced data. If 70% of complaints are "Low" priority, a model that always predicts "Low" gets 70% accuracy without learning anything.

**F1 Score** = harmonic mean of Precision and Recall. Balances the cost of false positives and false negatives. Preferred over accuracy for classification tasks.
- **Precision**: Of all complaints predicted as "Urgent", how many actually were?
- **Recall**: Of all actual "Urgent" complaints, how many did we correctly flag?

**Macro F1** = average F1 across all classes, treating each class equally regardless of size. Critical for imbalanced datasets.

**Matthews Correlation Coefficient (MCC)** is the most robust single metric for multi-class classification. Ranges from -1 (perfectly wrong) to +1 (perfectly correct). Unlike F1, it accounts for all cells of the confusion matrix.

**Cohen's Kappa** measures agreement between the model and ground truth *beyond what would be expected by chance*. A Kappa of 0.8+ indicates strong agreement.

**AUC-ROC** (Area Under the Receiver Operating Characteristic Curve) measures the model's ability to discriminate between classes across all classification thresholds. An AUC of 1.0 is perfect; 0.5 is random guessing.

**Calibration** measures whether the model's confidence scores are trustworthy. A well-calibrated model that says "70% confident" should be correct 70% of the time. Overconfident models (claiming 99% when they're often wrong) are dangerous in production.

---

### Cross-Validation

**Train/Val/Test Split**: A single split risks overfitting to the specific data that happened to end up in validation. You tune hyperparameters on val, and eventually even those choices overfit.

**K-Fold Cross-Validation** splits data into K folds. The model trains K times, each time using a different fold as validation. Result: every sample is validated exactly once. You get **mean ± std** across K folds — far more reliable than a single number.

**Stratified K-Fold** ensures each fold has the same class distribution as the full dataset. Critical for imbalanced data (e.g., if only 5% of complaints are "Urgent", stratification ensures each fold has ~5% Urgent, not 0% or 20%).

---

### Model Optimization

**ONNX** (Open Neural Network Exchange) is an open format for ML models. Converting a PyTorch model to ONNX allows it to run on optimized inference engines (ONNX Runtime) that are faster than native PyTorch on CPU. Typical speedup: 2–4×.

**Quantization** reduces the numerical precision of model weights:
- **FP32**: 32-bit floating point (default). Full precision.
- **INT8**: 8-bit integer. ~4× smaller, ~2× faster, <1% accuracy drop in most cases.
- **Dynamic quantization**: Applied post-training, no retraining needed. DistilBERT goes from 267MB → ~70MB.

**Knowledge Distillation** trains a small "student" model to match the output probabilities of a large "teacher" model. The student learns not just *what* the correct answer is, but *how confident* the teacher was about each class — this soft-label supervision transfers more knowledge than hard labels alone.

---

### Data Augmentation

**Paraphrase Augmentation**: Generating semantically equivalent but differently-worded versions of existing text. Helps models learn invariance to surface-level phrasing.

**Back-Translation**: Translate English → Hindi → English. The round-trip produces natural paraphrases because translation introduces lexical and syntactic variation while preserving meaning.

**Noise Injection**: Deliberately adding typos, abbreviations, and inconsistent formatting to training data. Forces models to be robust to the messy reality of user-generated text.

---

## 🗂️ Project Structure

```
complaint-system/
├── app.py                      # FastAPI server with prediction endpoints
├── classification_inference.py # Category prediction (DistilBERT)
├── urgency_inference.py        # Priority prediction (XGBoost + features)
├── requirements.txt            # All dependencies with version pins
│
├── notebooks/
│   ├── 01-dataset-generation.ipynb  # Data creation, augmentation, quality analysis
│   ├── 02-eda.ipynb                 # Exploratory data analysis, distributions
│   ├── 03-classification.ipynb      # All category models + comparison
│   ├── 04-priority.ipynb            # Priority models + SHAP analysis
│   ├── 05-evaluation.ipynb          # Cross-validation, significance tests, error analysis
│   └── (06-optimization.ipynb)      # ONNX export, quantization benchmarks [planned]
│
├── models/                     # Saved model weights
│   ├── distilbert-finetuned/   # Fine-tuned DistilBERT for classification
│   └── xgboost_priority.pkl    # Trained XGBoost priority model
│
├── dataset/                    # Generated datasets
└── training/                   # Training scripts
```

---

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
pip install -r requirements.txt
```

### Run the API

```bash
uvicorn app:app --reload --port 8000
```

### Make a Prediction

```bash
curl -X POST "http://localhost:8000/predict/both" \
     -H "Content-Type: application/json" \
     -d '{"text": "The electricity in Block D hostel has been out for 2 days. We cannot charge our devices or study at night."}'
```

**Response:**
```json
{
  "category": "Hostel Infrastructure",
  "priority": "Urgent",
  "category_confidence": 0.962,
  "priority_confidence": 0.887,
  "top_features": ["electricity", "out", "2 days", "cannot"]
}
```

---

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict/category` | POST | Returns category + confidence |
| `/predict/urgency` | POST | Returns priority level + SHAP features |
| `/predict/both` | POST | Returns full prediction object |
| `/health` | GET | Server health check |

---

## 🔄 ML Pipeline Walkthrough

### Phase 1: Data Engineering

**Problem**: 900 template-generated complaints with only ~10 unique sentence patterns per category. A model trained on this doesn't learn language — it memorizes templates.

**Solution**: Multi-strategy augmentation pipeline
1. LLM-assisted generation (200–500 diverse samples/category)
2. Paraphrase model (T5-based) for semantic variants
3. Back-translation (English → Hindi → English)
4. Noise injection (typos, abbreviations, mixed case)

**Target**: 3,000–5,000 samples with realistic variance

---

### Phase 2: Model Selection

**Why we compare 6+ models** instead of just training DistilBERT:

A single model result tells you nothing. A comparison table tells you:
- Is the accuracy gap between SVM and DistilBERT worth the 100× inference cost?
- Does BiLSTM match DistilBERT? (If yes, you don't need transformers.)
- What's the simplest model that reaches an acceptable performance threshold?

Systematic comparison is what separates **scientific thinking** from **cargo-cult ML**.

---

### Phase 3: Evaluation Rigor

**Why single train/test split is insufficient:**

If your test set happens to have easy samples, your accuracy is inflated. If it has hard samples, it's deflated. A single number is not statistically reliable.

**5-fold cross-validation** reports `mean F1 ± std`:
- Mean tells you expected performance
- Std tells you variance (high variance = model is sensitive to data distribution)
- You can use McNemar's test to verify that DistilBERT is *statistically significantly* better than SVM

---

### Phase 4: Explainability

**Why explainability matters in production:**

College administrators need to trust the system. *"The AI said it's Urgent"* is not actionable. *"Flagged as Urgent because: 'electricity outage' (high-weight urgency term), 'Block D' (location entity), '2 days' (duration > 24h threshold)"* is.

SHAP values turn the black box into a glass box.

---

### Phase 5: Optimization

**Why optimize if accuracy is already high?**

In production, inference cost matters. If 5,000 students submit complaints during exam season:
- DistilBERT FP32: 5,000 × 50ms = **250 seconds**
- DistilBERT INT8 (ONNX): 5,000 × 25ms = **125 seconds**

Quantization cuts that in half with <1% F1 drop. At scale, this is the difference between a responsive system and a queued backlog.

---

## 📈 Results Summary

> Results will be updated after Phase 2 and Phase 3 completion.

| Model | Macro F1 | Inference (ms) | Size (MB) |
|-------|----------|----------------|-----------|
| Naive Bayes + TF-IDF | — | ~1 | ~2 |
| SVM + TF-IDF | — | ~1 | ~2 |
| Logistic Regression + TF-IDF | 97.2% | ~1 | ~2 |
| BiLSTM + GloVe | — | ~10 | ~50 |
| DistilBERT (FP32) | 99.4%* | ~50 | 267 |
| DistilBERT (INT8, ONNX) | — | ~25 | ~70 |
| BERT-base (FP32) | — | ~100 | 440 |

*\*Measured on synthetic template data — likely inflated. Will re-evaluate on v2 dataset.*

---

## ⚠️ Known Limitations & Honest Caveats

| Limitation | Impact | Mitigation |
|-----------|--------|------------|
| Synthetic training data | Model may fail on real student language patterns | LLM augmentation + noise injection in v2 |
| Priority labels are rule-derived | Model learns the heuristic, not true urgency | LLM-assisted labelling with annotation rubric |
| Class imbalance in priority | Urgent/Low dominate, Medium underrepresented | Focal loss + stratified sampling |
| Single-language (English) | Non-English complaints fail | Back-translation adds some Hindi robustness |
| No human evaluation | Can't verify outputs are actually useful | Needs user study with real admins |

---

## 🗺️ Roadmap

- [x] Phase 1: Baseline classification (TF-IDF + LogReg + DistilBERT)
- [x] Phase 2: Priority model (XGBoost + feature engineering)
- [x] Phase 3: FastAPI inference server
- [x] Phase 4: Exploratory data analysis
- [ ] Phase 5: Improved synthetic data (LLM augmentation)
- [ ] Phase 6: Full model comparison (6 models) + cross-validation
- [ ] Phase 7: SHAP explainability + attention visualization
- [ ] Phase 8: ONNX export + INT8 quantization benchmarks
- [ ] Phase 9: Statistical significance testing

---

## 📚 Further Reading

| Topic | Resource |
|-------|----------|
| DistilBERT paper | [Sanh et al. 2019](https://arxiv.org/abs/1910.01108) |
| XGBoost paper | [Chen & Guestrin 2016](https://arxiv.org/abs/1603.02754) |
| SHAP explainability | [Lundberg & Lee 2017](https://arxiv.org/abs/1705.07874) |
| Knowledge distillation | [Hinton et al. 2015](https://arxiv.org/abs/1503.02531) |
| Calibration of neural networks | [Guo et al. 2017](https://arxiv.org/abs/1706.04599) |
| Data augmentation for NLP | [Wei & Zou 2019 (EDA)](https://arxiv.org/abs/1901.11196) |

---

## 🤝 Contributing

This project is primarily a learning exercise, but contributions that improve clarity, add missing benchmarks, or fix documented bugs are welcome.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
