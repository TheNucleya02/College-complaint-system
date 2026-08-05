# ML-Focused Improvement Plan — College Complaint System

## Goal
Transform this project from a basic "fine-tune DistilBERT + XGBoost" demo into a **portfolio-grade ML project** that demonstrates depth of understanding across data engineering, model selection, training methodology, evaluation rigour, and explainability.

---

## Current State — What You Have

| Component | Implementation | Current Performance |
|---|---|---|
| **Dataset** | 900 synthetic complaints, 9 categories (100 each), template-generated | Artificially clean — no noise, no real-world variance |
| **Classification** | TF-IDF+LogReg baseline → DistilBERT fine-tuned | Baseline: 97.2% F1 · DistilBERT: 99.4% F1 |
| **Priority** | Keyword-score relabelling → XGBoost on hand-crafted features + DistilBERT | Not clearly reported; ensemble averages two models |
| **Evaluation** | Single train/val/test split, accuracy + F1 + confusion matrix | No cross-validation, no statistical significance tests |
| **Inference** | FastAPI endpoints (`/predict/category`, `/predict/urgency`, `/predict/both`) | Model reloading bugs, no confidence thresholds |

> [!IMPORTANT]
> The 99.4% classification F1 is **misleadingly high**. The synthetic data is template-based (only ~900 samples, perfectly balanced, highly repetitive phrasing). A reviewer will immediately spot this as overfitting to trivial patterns, not genuine NLP understanding. The single most impactful improvement is fixing the data.

---

## Part 1 — Data Engineering (Highest Impact)

### 1.1 Better Synthetic Data Generation

Replace the current naive template approach with a multi-strategy data generation pipeline inside a **new notebook** ([dataset-generation-v2.ipynb](file:///Users/aman/Projects/Complaint-system/dataset-generation-v2.ipynb)):

- **LLM-augmented generation**: Use an LLM API (e.g., Gemini, GPT) to generate 200–500 diverse, realistic complaints per category with controlled variation in tone, length, vocabulary, slang, and typos
- **Paraphrase augmentation**: Use a paraphrase model (e.g., `humarin/chatgpt_paraphraser_on_T5_base`) to create semantic variants of existing complaints
- **Back-translation augmentation**: Translate English → Hindi → English (or another intermediate language) to get natural paraphrases
- **Noise injection**: Add realistic typos, abbreviations ("wifi" → "wi-fi", "doesnt" → "doesn't"), mixed case, extra punctuation
- **Scale**: Target **3,000–5,000 samples** total (still manageable without GPU farming)

### 1.2 Fix Priority Labelling

The current approach ([dataset-p1.ipynb](file:///Users/aman/Projects/Complaint-system/dataset-p1.ipynb)) uses a **rule-based urgency scorer to label priority** — but then trains an ML model to replicate those rules. This is circular; the model can never outperform the heuristic it was trained on.

**Fix**: 
- Use **LLM-assisted labelling** with clear annotation guidelines (provide a rubric of what constitutes Low/Medium/High/Urgent with concrete examples)
- Add **inter-annotator agreement** (have the LLM label twice with different system prompts, measure Cohen's Kappa, resolve disagreements)
- Address **class imbalance** properly (current: Urgent 40%, Low 29%, High 17%, Medium 15%) using stratified splits + class weights or focal loss

### 1.3 Proper Data Splits and Versioning

- Implement **stratified K-fold cross-validation** (K=5) alongside the held-out test set
- Save split indices to a JSON file for perfect reproducibility
- Add a data card / dataset documentation section to the notebook: source, size, class distribution, generation method, known limitations

---

## Part 2 — Model Architecture & Training

### 2.1 Classification: Add More Baselines

Currently you have only 2 models. A strong ML portfolio shows **systematic comparison**. Add these in [classification-p2.ipynb](file:///Users/aman/Projects/Complaint-system/classification-p2.ipynb):

| Model | Why It Shows Skill |
|---|---|
| Naive Bayes (MultinomialNB + TF-IDF) | Classic text classification baseline — fast, interpretable |
| SVM (LinearSVC + TF-IDF) | Often beats LogReg on text; shows awareness of kernel methods |
| Random Forest / Gradient Boosted Trees + TF-IDF | Shows tree-based approach comparison |
| BiLSTM + GloVe/Word2Vec embeddings | Shows you understand sequential models and word embeddings |
| BERT-base (not just DistilBERT) | Compare full model vs. distilled — quantify the accuracy/speed tradeoff |

### 2.2 Priority: Richer Feature Engineering for XGBoost

Current features ([urgency_inference.py](file:///Users/aman/Projects/Complaint-system/urgency_inference.py)) are basic keyword counts. Add in [urgency-p3.ipynb](file:///Users/aman/Projects/Complaint-system/urgency-p3.ipynb):

- **Sentiment features**: Use a pre-trained sentiment model (e.g., `cardiffnlp/twitter-roberta-base-sentiment`) to extract sentiment polarity and intensity scores
- **Named entity features**: Count of location mentions, infrastructure terms, etc.
- **TF-IDF features**: Top-K TF-IDF features from the text (sparse vector, fed into XGBoost alongside hand-crafted features)
- **DistilBERT [CLS] embedding**: Extract the 768-dim [CLS] token embedding and PCA/UMAP it down to 50–100 dims — feed into XGBoost
- **Text readability**: Flesch-Kincaid score, average sentence length, vocabulary richness
- **Feature importance analysis**: Plot XGBoost feature importances, SHAP summary plots

### 2.3 Hyperparameter Tuning

Currently all hyperparameters are hardcoded. Add:

- **Optuna / Ray Tune** for DistilBERT: search over learning rate (1e-5 to 5e-5), batch size (8, 16, 32), warmup ratio, weight decay, number of epochs
- **GridSearchCV or Optuna** for XGBoost: search over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`
- **Log all trials** using a simple CSV or MLflow-style tracking
- Show final best hyperparameters and performance improvement over defaults

### 2.4 Training Improvements

- **Label smoothing** in cross-entropy loss for DistilBERT (reduces overconfidence)
- **Focal loss** for priority model (handles class imbalance better than simple class weights)
- **Gradient accumulation** to simulate larger batch sizes on limited hardware
- **Mixed precision training** (`torch.cuda.amp`) — even if CPU-only, show the code path and document speedup expectations
- **Learning rate warm-up + cosine annealing** (currently only linear schedule with warmup)

---

## Part 3 — Rigorous Evaluation (Critical for Credibility)

### 3.1 Metrics Beyond Accuracy

Add to both notebooks:

| Metric | Why |
|---|---|
| **Per-class Precision, Recall, F1** | Already present — keep |
| **Macro & Weighted F1** | Already present — keep |
| **Matthews Correlation Coefficient (MCC)** | Better than accuracy for imbalanced data |
| **Cohen's Kappa** | Measures agreement beyond chance |
| **Top-K accuracy** | For cases where the correct class is in the top 2-3 predictions |
| **AUC-ROC (per-class, macro)** | Shows discriminative power across thresholds |
| **Calibration curve** | Shows if predicted probabilities are trustworthy |
| **Prediction entropy histogram** | Distribution of model uncertainty |

### 3.2 Cross-Validation

- Replace single split with **5-fold stratified CV** for all non-transformer models
- For DistilBERT (expensive), use **3-fold CV** or at minimum report **mean ± std over 3 random seeds**
- Report **mean ± std** for all metrics to show statistical stability

### 3.3 Statistical Significance

- **McNemar's test** between baseline vs. DistilBERT predictions
- **Paired t-test** across CV folds for non-transformer comparisons
- **Confidence intervals** on test-set metrics using bootstrap (1000 resamples)

### 3.4 Error Analysis

This is what separates good ML work from tutorial-level code:

- **Confusion matrix deep-dive**: Which category pairs are most confused? Manually inspect the misclassified examples. Are they genuinely ambiguous?
- **Hardest examples**: Sort test set by prediction entropy (most uncertain predictions). Analyze what makes them hard
- **Length/complexity analysis**: Does model performance degrade on very short or very long complaints?
- **Error type taxonomy**: Create a table: `{error_type: count}` — e.g., "category overlap", "sarcasm/irony", "negation handling", "multi-topic complaint"

---

## Part 4 — Explainability & Interpretability

### 4.1 SHAP / LIME for XGBoost

- **SHAP summary plot**: Global feature importances for priority prediction
- **SHAP force plot**: For individual predictions — show which features pushed the prediction to "Urgent" vs "Low"
- **SHAP dependence plot**: Show how `urgent_keyword_count` or `caps_ratio` interacts with prediction

### 4.2 Attention Visualization for DistilBERT

- Extract **attention weights** from the last transformer layer
- Visualize which tokens the model attends to for classification decisions
- Use **BertViz** or a custom heatmap to create publication-quality attention visualizations

### 4.3 Integrated Gradients / Token Attribution

- Use `captum` (PyTorch attribution library) to compute **token-level importance scores**
- For a given complaint, show which words most influenced the classification
- This is a high-signal ML skill demonstration

### 4.4 Confidence Calibration

- Plot **reliability diagram** (predicted probability vs actual accuracy)
- Apply **temperature scaling** post-hoc calibration if the model is overconfident
- Add confidence thresholds: if `max_probability < 0.6`, flag as "needs human review" — demonstrates awareness of deployment concerns

---

## Part 5 — Model Optimization & Export

### 5.1 ONNX Export

- Convert DistilBERT to **ONNX format** using `optimum` or `torch.onnx.export`
- Benchmark inference latency: PyTorch vs ONNX Runtime
- This demonstrates awareness of production deployment constraints

### 5.2 Quantization

- Apply **dynamic INT8 quantization** to the DistilBERT model
- Measure: model size reduction (267MB → ~70MB expected), latency improvement, and accuracy drop
- Show the accuracy-efficiency Pareto curve

### 5.3 Model Size Comparison Table

| Model | Size (MB) | Inference Time (ms) | F1 (Macro) |
|---|---|---|---|
| TF-IDF + LogReg | ~2 | ~1 | X.XX |
| TF-IDF + SVM | ~2 | ~1 | X.XX |
| DistilBERT (FP32) | 267 | ~50 | X.XX |
| DistilBERT (INT8) | ~70 | ~25 | X.XX |
| DistilBERT (ONNX) | ~130 | ~20 | X.XX |
| BERT-base (FP32) | 440 | ~100 | X.XX |

---

## Part 6 — Code & Repo Quality

### 6.1 Fix Existing Bugs

- [urgency_inference.py L273-274](file:///Users/aman/Projects/Complaint-system/urgency_inference.py#L273-L274): Duplicate `return result` — dead code
- [classification_inference.py](file:///Users/aman/Projects/Complaint-system/classification_inference.py): Reloads models from disk on every prediction call — should cache
- [app.py L529-537](file:///Users/aman/Projects/Complaint-system/app.py#L529-L537): `requirements.txt` is just a string constant inside the file — extract to a real `requirements.txt`
- Remove inline `# %%` test cells from [urgency_inference.py L483-536](file:///Users/aman/Projects/Complaint-system/urgency_inference.py#L483-L536) — move to a test file or separate notebook

### 6.2 Add a Proper `requirements.txt`

```
torch>=2.0
transformers>=4.30
xgboost>=1.7
scikit-learn>=1.2
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
shap>=0.42
captum>=0.6
optuna>=3.3
onnx>=1.14
onnxruntime>=1.15
imbalanced-learn>=0.11
fastapi>=0.100
uvicorn>=0.22
pydantic>=2.0
```

### 6.3 Fix README

The current [README.md](file:///Users/aman/Projects/Complaint-system/README.md) references non-existent paths (`src/training/`, `api/app.py`, `docs/api_documentation.md`). Rewrite it with:

- Accurate project structure
- Actual model performance results table
- Methodology summary (data → baselines → DistilBERT → evaluation → explainability)
- Clear instructions for reproduction

### 6.4 Notebook Organization

Restructure notebooks into a clear pipeline:

| Notebook | Purpose |
|---|---|
| `01-data-generation.ipynb` | Data creation, augmentation, quality analysis |
| `02-eda.ipynb` | Exploratory data analysis — text length distributions, word clouds, class overlap analysis |
| `03-classification.ipynb` | All classification models, hyperparameter tuning, cross-validation, comparison |
| `04-priority.ipynb` | Priority models, feature engineering, ensemble, comparison |
| `05-explainability.ipynb` | SHAP, attention viz, captum, calibration, error analysis |
| `06-optimization.ipynb` | ONNX export, quantization, latency benchmarks |

---

## Implementation Priority

| Phase | Scope | Key Deliverables |
|---|---|---|
| **Phase 1** | Data quality + more baselines | Better synthetic data, 4-5 model comparison table, stratified CV |
| **Phase 2** | Training rigor | Hyperparameter tuning (Optuna), focal loss, advanced metrics (MCC, AUC-ROC), cross-validation with mean±std |
| **Phase 3** | Explainability | SHAP plots, attention visualizations, token attribution, error analysis, calibration |
| **Phase 4** | Optimization + polish | ONNX export, quantization benchmarks, README rewrite, notebook cleanup |

---

## Open Questions

> [!IMPORTANT]
> 1. **Do you have access to an LLM API** (Gemini, OpenAI, local Ollama) for better synthetic data generation? If not, we can stick to paraphrase + back-translation augmentation.
> 2. **GPU availability**: Do you have access to a GPU (local or Colab/Kaggle)? This affects whether we attempt BERT-base comparison and how many CV folds we do for transformers.
> 3. **Which phases are you most excited about?** I can start with whichever demonstrates the skills you most want to showcase.
> 4. **Timeline**: Is there a deadline (college submission, job application)? This determines how many phases we attempt.
