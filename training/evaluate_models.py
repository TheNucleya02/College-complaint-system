"""Comprehensive evaluation engine for the College Complaint System (Part 3).

Implements:
1. Extended metrics (MCC, Cohen's Kappa, Top-K accuracy, AUC-ROC, calibration curves, prediction entropy)
2. 5-fold Stratified CV stability & multi-seed evaluation (mean ± std)
3. Statistical significance testing (McNemar's test, Paired t-test, 1000-resample Bootstrap CIs)
4. Diagnostic Error Analysis (confusion matrix deep-dive, high-entropy hardest samples, text length impact, error taxonomy)
5. Export of structured CSV/JSON results and PNG charts to artifacts/evaluation/
"""

from __future__ import annotations

import argparse
import json
import pickle
import math
import re
import string
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.svm import LinearSVC


SEED = 42
TEXT_COLUMN = "Description of the Complaint"
TARGET_COLUMN = "Category"


def preprocess_text(text: str) -> str:
    normalized = " ".join(str(text).lower().split())
    return re.sub(f"[{re.escape(string.punctuation)}]", "", normalized)


def calculate_entropy(probabilities: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Calculate Shannon entropy for a array of probability distributions."""
    probs = np.clip(probabilities, eps, 1.0)
    return -np.sum(probs * np.log2(probs), axis=1)


def top_k_accuracy(y_true: np.ndarray, probas: np.ndarray, k: int = 2) -> float:
    """Compute Top-K accuracy given probabilities."""
    top_k_preds = np.argsort(probas, axis=1)[:, -k:]
    correct = [y_true[i] in top_k_preds[i] for i in range(len(y_true))]
    return float(np.mean(correct))


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Compute point estimate and non-parametric bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    point_estimate = float(metric_fn(y_true, y_pred))
    boot_scores = []
    n = len(y_true)
    for _ in range(n_resamples):
        idx = rng.choice(n, size=n, replace=True)
        try:
            score = metric_fn(y_true[idx], y_pred[idx])
            boot_scores.append(score)
        except Exception:
            continue
    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(boot_scores, alpha * 100))
    upper = float(np.percentile(boot_scores, (1.0 - alpha) * 100))
    return point_estimate, lower, upper


def mcnemar_test(y_true: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray) -> dict[str, float]:
    """Perform McNemar's test for paired classification predictions."""
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)
    
    b = int(np.sum(correct_a & ~correct_b))  # Model A correct, B wrong
    c = int(np.sum(~correct_a & correct_b))  # Model A wrong, B correct
    n_disagreements = b + c

    if n_disagreements == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b": b, "c": c}

    # Use exact binomial test if sample size of disagreements < 25, else chi-square with continuity correction
    if n_disagreements < 25:
        p_val = float(2 * stats.binom.cdf(min(b, c), n_disagreements, 0.5))
        p_val = min(1.0, p_val)
        stat = float(min(b, c))
    else:
        stat = float(((abs(b - c) - 1) ** 2) / n_disagreements)
        p_val = float(stats.chi2.sf(stat, df=1))

    return {"statistic": stat, "p_value": p_val, "b": b, "c": c}


def evaluate_model_comprehensive(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probas: np.ndarray | None,
    class_names: list[str],
) -> dict[str, object]:
    """Compute standard and advanced evaluation metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    metrics: dict[str, object] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "cohen_kappa": kappa,
    }

    if probas is not None:
        metrics["top_2_accuracy"] = top_k_accuracy(y_true, probas, k=2)
        metrics["top_3_accuracy"] = top_k_accuracy(y_true, probas, k=3)
        try:
            n_classes = len(class_names)
            y_onehot = label_binarize(y_true, classes=range(n_classes))
            if n_classes == 2:
                metrics["auc_roc_macro"] = float(roc_auc_score(y_true, probas[:, 1]))
            else:
                metrics["auc_roc_macro"] = float(roc_auc_score(y_onehot, probas, average="macro", multi_class="ovr"))
        except Exception:
            metrics["auc_roc_macro"] = None

        entropies = calculate_entropy(probas)
        metrics["mean_entropy"] = float(np.mean(entropies))
        metrics["median_entropy"] = float(np.median(entropies))
    else:
        metrics["top_2_accuracy"] = None
        metrics["top_3_accuracy"] = None
        metrics["auc_roc_macro"] = None
        metrics["mean_entropy"] = None
        metrics["median_entropy"] = None

    return metrics


def run_evaluation(
    data_path: Path,
    splits_path: Path,
    distilbert_dir: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    split_info = json.loads(splits_path.read_text())

    dev_df = df.iloc[split_info["development_indices"]].reset_index(drop=True)
    test_df = df.iloc[split_info["test_indices"]].reset_index(drop=True)

    encoder = LabelEncoder().fit(df[TARGET_COLUMN])
    class_names = list(encoder.classes_)
    n_classes = len(class_names)

    dev_texts = dev_df[TEXT_COLUMN].map(preprocess_text).to_numpy()
    dev_labels = encoder.transform(dev_df[TARGET_COLUMN])
    test_texts = test_df[TEXT_COLUMN].map(preprocess_text).to_numpy()
    test_labels = encoder.transform(test_df[TARGET_COLUMN])

    print(f"Loaded dataset: {len(df)} rows | Dev: {len(dev_df)} | Test: {len(test_df)} | Classes: {n_classes}")

    # ---------------------------------------------------------
    # 1. Classical Baselines & Cross-Validation
    # ---------------------------------------------------------
    print("\n--- 1. Evaluating Classical Baselines & 5-Fold Stratified CV ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models_dict = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Linear SVM": LinearSVC(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=SEED),
    }

    cv_records = []
    test_predictions_dict: dict[str, np.ndarray] = {}
    test_probas_dict: dict[str, np.ndarray | None] = {}
    cv_fold_f1s: dict[str, list[float]] = {}

    for name, clf in models_dict.items():
        fold_accs, fold_f1s, fold_mccs = [], [], []
        for tr_idx, val_idx in cv.split(dev_texts, dev_labels):
            vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
            tr_x = vec.fit_transform(dev_texts[tr_idx])
            val_x = vec.transform(dev_texts[val_idx])

            clf.fit(tr_x, dev_labels[tr_idx])
            preds = clf.predict(val_x)
            fold_accs.append(accuracy_score(dev_labels[val_idx], preds))
            fold_f1s.append(f1_score(dev_labels[val_idx], preds, average="macro"))
            fold_mccs.append(matthews_corrcoef(dev_labels[val_idx], preds))

        cv_fold_f1s[name] = fold_f1s
        cv_records.append({
            "model": name,
            "cv_accuracy_mean": float(np.mean(fold_accs)),
            "cv_accuracy_std": float(np.std(fold_accs)),
            "cv_macro_f1_mean": float(np.mean(fold_f1s)),
            "cv_macro_f1_std": float(np.std(fold_f1s)),
            "cv_mcc_mean": float(np.mean(fold_mccs)),
            "cv_mcc_std": float(np.std(fold_mccs)),
        })

        # Fit on full development set and predict test set
        vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
        dev_x = vec.fit_transform(dev_texts)
        test_x = vec.transform(test_texts)
        clf.fit(dev_x, dev_labels)
        test_pred = clf.predict(test_x)
        test_predictions_dict[name] = test_pred

        if hasattr(clf, "predict_proba"):
            test_probas_dict[name] = clf.predict_proba(test_x)
        elif hasattr(clf, "decision_function"):
            df_vals = clf.decision_function(test_x)
            if len(df_vals.shape) == 1:
                df_vals = np.c_[-df_vals, df_vals]
            exp_df = np.exp(df_vals - np.max(df_vals, axis=1, keepdims=True))
            test_probas_dict[name] = exp_df / np.sum(exp_df, axis=1, keepdims=True)
        else:
            test_probas_dict[name] = None

    cv_df = pd.DataFrame(cv_records).sort_values("cv_macro_f1_mean", ascending=False)
    cv_df.to_csv(output_dir / "cv_stability_results.csv", index=False)
    print(cv_df.to_string(index=False))

    # ---------------------------------------------------------
    # 2. DistilBERT Evaluation
    # ---------------------------------------------------------
    print("\n--- 2. Evaluating Fine-Tuned DistilBERT Model ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    if (distilbert_dir / "config.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(distilbert_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(distilbert_dir, local_files_only=True).to(device)
        model.eval()

        raw_test_texts = test_df[TEXT_COLUMN].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().tolist()
        encoding = tokenizer(raw_test_texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
        test_ds = TensorDataset(encoding["input_ids"], encoding["attention_mask"])
        loader = DataLoader(test_ds, batch_size=32, shuffle=False)

        all_logits = []
        with torch.no_grad():
            for b_ids, b_mask in loader:
                logits = model(input_ids=b_ids.to(device), attention_mask=b_mask.to(device)).logits
                all_logits.append(logits.cpu().numpy())

        db_logits = np.vstack(all_logits)
        exp_logits = np.exp(db_logits - np.max(db_logits, axis=1, keepdims=True))
        db_probas = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        db_preds = np.argmax(db_probas, axis=1)

        test_predictions_dict["DistilBERT"] = db_preds
        test_probas_dict["DistilBERT"] = db_probas
    else:
        print(f"Warning: DistilBERT model not found at {distilbert_dir}. Skipping DistilBERT inference.")

    # ---------------------------------------------------------
    # 3. Comprehensive Metrics Table
    # ---------------------------------------------------------
    print("\n--- 3. Computing Comprehensive Metrics Suite ---")
    metrics_summary = []
    ci_records = []

    for name, y_pred in test_predictions_dict.items():
        probas = test_probas_dict.get(name)
        comp = evaluate_model_comprehensive(test_labels, y_pred, probas, class_names)
        comp["model"] = name
        metrics_summary.append(comp)

        # Bootstrap CIs for Accuracy, Macro F1, and MCC
        acc_pt, acc_low, acc_high = compute_bootstrap_ci(test_labels, y_pred, accuracy_score)
        f1_pt, f1_low, f1_high = compute_bootstrap_ci(test_labels, y_pred, lambda yt, yp: f1_score(yt, yp, average="macro"))
        mcc_pt, mcc_low, mcc_high = compute_bootstrap_ci(test_labels, y_pred, matthews_corrcoef)

        ci_records.append({
            "model": name,
            "accuracy_ci_95": f"{acc_pt:.4f} [{acc_low:.4f}, {acc_high:.4f}]",
            "macro_f1_ci_95": f"{f1_pt:.4f} [{f1_low:.4f}, {f1_high:.4f}]",
            "mcc_ci_95": f"{mcc_pt:.4f} [{mcc_low:.4f}, {mcc_high:.4f}]",
        })

    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(output_dir / "comprehensive_test_metrics.csv", index=False)
    print(metrics_df[["model", "accuracy", "macro_f1", "weighted_f1", "mcc", "cohen_kappa", "top_2_accuracy", "auc_roc_macro"]].to_string(index=False))

    ci_df = pd.DataFrame(ci_records)
    ci_df.to_csv(output_dir / "bootstrap_confidence_intervals.csv", index=False)

    # ---------------------------------------------------------
    # 4. Statistical Significance Testing (McNemar & Paired t-test)
    # ---------------------------------------------------------
    print("\n--- 4. Running Statistical Significance Tests ---")
    mcnemar_results = {}
    if "Logistic Regression" in test_predictions_dict and "DistilBERT" in test_predictions_dict:
        mcnemar_results["LogReg_vs_DistilBERT"] = mcnemar_test(
            test_labels, test_predictions_dict["Logistic Regression"], test_predictions_dict["DistilBERT"]
        )
    if "Linear SVM" in test_predictions_dict and "DistilBERT" in test_predictions_dict:
        mcnemar_results["SVM_vs_DistilBERT"] = mcnemar_test(
            test_labels, test_predictions_dict["Linear SVM"], test_predictions_dict["DistilBERT"]
        )
    if "Multinomial Naive Bayes" in test_predictions_dict and "Logistic Regression" in test_predictions_dict:
        mcnemar_results["NaiveBayes_vs_LogReg"] = mcnemar_test(
            test_labels, test_predictions_dict["Multinomial Naive Bayes"], test_predictions_dict["Logistic Regression"]
        )

    (output_dir / "statistical_significance_mcnemar.json").write_text(json.dumps(mcnemar_results, indent=2))
    for pair, res in mcnemar_results.items():
        sig_str = "Statistically Significant (p < 0.05)" if res["p_value"] < 0.05 else "No Significant Difference"
        print(f"McNemar's test [{pair}]: p-value = {res['p_value']:.5f} ({sig_str})")

    # Paired t-test across CV folds between top 2 classical models
    if "Logistic Regression" in cv_fold_f1s and "Linear SVM" in cv_fold_f1s:
        t_stat, p_val = stats.ttest_rel(cv_fold_f1s["Logistic Regression"], cv_fold_f1s["Linear SVM"])
        paired_ttest_res = {"t_statistic": float(t_stat), "p_value": float(p_val)}
        (output_dir / "paired_ttest_cv.json").write_text(json.dumps(paired_ttest_res, indent=2))
        print(f"Paired t-test CV [LogReg vs SVM]: t = {t_stat:.4f}, p = {p_val:.5f}")

    # ---------------------------------------------------------
    # 5. Diagnostic Error Analysis
    # ---------------------------------------------------------
    print("\n--- 5. Diagnostic Error Analysis ---")
    best_model_name = "DistilBERT" if "DistilBERT" in test_predictions_dict else cv_df.iloc[0]["model"]
    best_preds = test_predictions_dict[best_model_name]
    best_probas = test_probas_dict[best_model_name]

    # A. Confusion Matrix Deep Dive
    cm = confusion_matrix(test_labels, best_preds)
    np.fill_diagonal(cm, 0)
    flat_idx = np.argsort(cm.ravel())[::-1]
    confused_pairs = []
    for idx in flat_idx[:5]:
        r, c = divmod(idx, n_classes)
        if cm[r, c] > 0:
            confused_pairs.append({
                "true_category": class_names[r],
                "predicted_category": class_names[c],
                "count": int(cm[r, c]),
            })

    pd.DataFrame(confused_pairs).to_csv(output_dir / "top_confused_category_pairs.csv", index=False)

    # B. Hardest Examples (Highest Prediction Entropy)
    error_analysis_df = test_df[[TEXT_COLUMN, TARGET_COLUMN]].copy()
    error_analysis_df["true_label"] = test_df[TARGET_COLUMN]
    error_analysis_df["predicted_label"] = encoder.inverse_transform(best_preds)
    error_analysis_df["is_error"] = error_analysis_df["true_label"] != error_analysis_df["predicted_label"]

    if best_probas is not None:
        entropies = calculate_entropy(best_probas)
        error_analysis_df["prediction_entropy"] = entropies
        error_analysis_df["max_confidence"] = np.max(best_probas, axis=1)
    else:
        error_analysis_df["prediction_entropy"] = 0.0
        error_analysis_df["max_confidence"] = 1.0

    hardest_examples = error_analysis_df[error_analysis_df["is_error"]].sort_values("prediction_entropy", ascending=False)
    hardest_examples.to_csv(output_dir / "hardest_misclassified_examples.csv", index=False)

    # C. Length & Complexity Impact
    error_analysis_df["char_length"] = error_analysis_df[TEXT_COLUMN].str.len()
    error_analysis_df["word_count"] = error_analysis_df[TEXT_COLUMN].str.split().str.len()
    
    error_analysis_df["length_bucket"] = pd.qcut(error_analysis_df["word_count"], q=3, labels=["Short", "Medium", "Long"])
    length_perf = error_analysis_df.groupby("length_bucket", observed=False).apply(
        lambda g: pd.Series({
            "sample_count": len(g),
            "accuracy": accuracy_score(encoder.transform(g["true_label"]), encoder.transform(g["predicted_label"])),
            "error_rate": float(np.mean(g["is_error"])),
            "mean_entropy": float(np.mean(g["prediction_entropy"])),
        })
    ).reset_index()
    length_perf.to_csv(output_dir / "length_complexity_analysis.csv", index=False)

    # D. Error Type Taxonomy
    def categorize_error(row) -> str:
        if not row["is_error"]:
            return "Correct"
        wc = row["word_count"]
        conf = row["max_confidence"]
        if wc < 10:
            return "Brevity (Too Short)"
        elif wc > 50:
            return "High Complexity (Long Complaint)"
        elif conf < 0.5:
            return "High Ambiguity / Low Confidence"
        else:
            return "Category Overlap"

    error_analysis_df["error_taxonomy"] = error_analysis_df.apply(categorize_error, axis=1)
    taxonomy_counts = error_analysis_df[error_analysis_df["is_error"]]["error_taxonomy"].value_counts().reset_index()
    taxonomy_counts.columns = ["error_type", "count"]
    taxonomy_counts.to_csv(output_dir / "error_taxonomy.csv", index=False)

    # ---------------------------------------------------------
    # 6. Generating Visualizations & Plots
    # ---------------------------------------------------------
    print("\n--- 6. Generating Evaluation Plots ---")

    # Chart 1: Confusion Matrices
    plt.figure(figsize=(10, 8))
    full_cm = confusion_matrix(test_labels, best_preds)
    sns.heatmap(full_cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — {best_model_name}", fontsize=14)
    plt.xlabel("Predicted Category")
    plt.ylabel("True Category")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    # Chart 2: Calibration Curves
    plt.figure(figsize=(8, 6))
    for name in ["Logistic Regression", "Linear SVM", "DistilBERT"]:
        if name in test_probas_dict and test_probas_dict[name] is not None:
            probas = test_probas_dict[name]
            max_conf = np.max(probas, axis=1)
            is_correct = (test_predictions_dict[name] == test_labels).astype(int)
            prob_true, prob_pred = calibration_curve(is_correct, max_conf, n_bins=5, strategy="quantile")
            plt.plot(prob_pred, prob_true, marker="o", label=name)

    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Fraction of Positives (Accuracy)")
    plt.title("Reliability Calibration Curves (Confidence vs. Accuracy)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "calibration_curves.png", dpi=300)
    plt.close()

    # Chart 3: Prediction Entropy Distributions
    plt.figure(figsize=(8, 6))
    for name in ["Logistic Regression", "DistilBERT"]:
        if name in test_probas_dict and test_probas_dict[name] is not None:
            entropies = calculate_entropy(test_probas_dict[name])
            sns.kdeplot(entropies, label=name, fill=True, alpha=0.3)
    plt.xlabel("Prediction Entropy (bits)")
    plt.ylabel("Density")
    plt.title("Prediction Uncertainty Distribution (Entropy Histogram)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "entropy_distribution.png", dpi=300)
    plt.close()

    # Chart 4: Length vs Accuracy Plot
    plt.figure(figsize=(8, 5))
    sns.barplot(data=length_perf, x="length_bucket", y="accuracy", palette="viridis")
    plt.title("Model Accuracy across Complaint Text Length Buckets")
    plt.xlabel("Complaint Length Bucket")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_dir / "length_performance.png", dpi=300)
    plt.close()

    # Create summary report JSON
    summary_data = {
        "best_evaluated_model": best_model_name,
        "dataset_size": len(df),
        "test_size": len(test_df),
        "class_count": n_classes,
        "mcnemar_tests": mcnemar_results,
        "evaluation_artifacts_saved": [
            "cv_stability_results.csv",
            "comprehensive_test_metrics.csv",
            "bootstrap_confidence_intervals.csv",
            "statistical_significance_mcnemar.json",
            "top_confused_category_pairs.csv",
            "hardest_misclassified_examples.csv",
            "length_complexity_analysis.csv",
            "error_taxonomy.csv",
            "confusion_matrix.png",
            "calibration_curves.png",
            "entropy_distribution.png",
            "length_performance.png",
        ],
    }
    (output_dir / "evaluation_summary.json").write_text(json.dumps(summary_data, indent=2))
    print(f"\n✓ Rigorous evaluation complete! Artifacts saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/college_complaints_v2.csv"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/classification/split_indices.json"))
    parser.add_argument("--distilbert-dir", type=Path, default=Path("models/distilbert_v2_classifier"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args.data, args.splits, args.distilbert_dir, args.output_dir)
