"""Reproducible classical baselines for complaint-category prediction.

The script deliberately keeps the final test split separate from model selection:
five-fold stratified CV on the development split selects a model; only the winner
is then fitted on all development data and evaluated on the held-out test set.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import string
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


TEXT_COLUMN = "Description of the Complaint"
TARGET_COLUMN = "Category"
SEED = 42


def preprocess_text(text: str) -> str:
    """Match the original baseline's normalization while keeping the raw CSV intact."""
    normalized = " ".join(str(text).lower().split())
    return re.sub(f"[{re.escape(string.punctuation)}]", "", normalized)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object
    max_features: int
    needs_dense_features: bool = False

    def build_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=2,
        )


def model_specs() -> list[ModelSpec]:
    """Return deliberately modest baselines suitable for the small v2 dataset."""
    return [
        ModelSpec("Multinomial Naive Bayes", MultinomialNB(), 5000),
        ModelSpec("Logistic Regression", LogisticRegression(max_iter=1000, random_state=SEED), 5000),
        ModelSpec("Linear SVM", LinearSVC(random_state=SEED), 5000),
        ModelSpec(
            "Random Forest",
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
            1000,
            True,
        ),
        ModelSpec(
            "Gradient Boosting",
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED),
            300,
            True,
        ),
    ]


def features_for(spec: ModelSpec, vectorizer: TfidfVectorizer, texts: np.ndarray, *, fit: bool) -> np.ndarray:
    matrix = vectorizer.fit_transform(texts) if fit else vectorizer.transform(texts)
    return matrix.toarray() if spec.needs_dense_features else matrix


def evaluate_cv(spec: ModelSpec, texts: np.ndarray, labels: np.ndarray, folds: StratifiedKFold) -> dict[str, object]:
    fold_accuracy: list[float] = []
    fold_f1: list[float] = []
    fold_seconds: list[float] = []

    for train_idx, validation_idx in folds.split(texts, labels):
        vectorizer = spec.build_vectorizer()
        train_features = features_for(spec, vectorizer, texts[train_idx], fit=True)
        validation_features = features_for(spec, vectorizer, texts[validation_idx], fit=False)

        started = perf_counter()
        spec.estimator.fit(train_features, labels[train_idx])
        predictions = spec.estimator.predict(validation_features)
        fold_seconds.append(perf_counter() - started)
        fold_accuracy.append(accuracy_score(labels[validation_idx], predictions))
        fold_f1.append(f1_score(labels[validation_idx], predictions, average="macro"))

    return {
        "model": spec.name,
        "cv_accuracy_mean": float(np.mean(fold_accuracy)),
        "cv_accuracy_std": float(np.std(fold_accuracy)),
        "cv_macro_f1_mean": float(np.mean(fold_f1)),
        "cv_macro_f1_std": float(np.std(fold_f1)),
        "mean_fit_predict_seconds": float(np.mean(fold_seconds)),
    }


def run(data_path: Path, output_dir: Path, test_size: float = 0.2, folds: int = 5) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required_columns = {TEXT_COLUMN, TARGET_COLUMN}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df[[TEXT_COLUMN, TARGET_COLUMN]].isna().any().any():
        raise ValueError("Text and category values must be present for every row.")

    texts = df[TEXT_COLUMN].map(preprocess_text).to_numpy()
    labels = df[TARGET_COLUMN].to_numpy()
    indices = np.arange(len(df))
    dev_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=SEED, stratify=labels)
    dev_texts, dev_labels = texts[dev_idx], labels[dev_idx]
    test_texts, test_labels = texts[test_idx], labels[test_idx]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_indices.json").write_text(
        json.dumps({"seed": SEED, "development_indices": dev_idx.tolist(), "test_indices": test_idx.tolist()}, indent=2)
    )

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    specs = model_specs()
    results = pd.DataFrame([evaluate_cv(spec, dev_texts, dev_labels, cv) for spec in specs])
    results = results.sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)
    results.to_csv(output_dir / "classical_cv_results.csv", index=False)

    winning_name = results.iloc[0]["model"]
    winning_spec = next(spec for spec in specs if spec.name == winning_name)
    vectorizer = winning_spec.build_vectorizer()
    development_features = features_for(winning_spec, vectorizer, dev_texts, fit=True)
    test_features = features_for(winning_spec, vectorizer, test_texts, fit=False)
    winning_spec.estimator.fit(development_features, dev_labels)
    test_predictions = winning_spec.estimator.predict(test_features)

    test_metrics = {
        "selected_model": winning_name,
        "test_accuracy": accuracy_score(test_labels, test_predictions),
        "test_macro_f1": f1_score(test_labels, test_predictions, average="macro"),
    }
    (output_dir / "selected_model_test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    pd.DataFrame(classification_report(test_labels, test_predictions, output_dict=True, zero_division=0)).T.to_csv(
        output_dir / "selected_model_test_report.csv"
    )

    error_analysis = df.iloc[test_idx][[TEXT_COLUMN, TARGET_COLUMN]].copy()
    error_analysis["predicted_category"] = test_predictions
    error_analysis = error_analysis[error_analysis[TARGET_COLUMN] != error_analysis["predicted_category"]]
    error_analysis.to_csv(output_dir / "selected_model_errors.csv", index=False)

    with (output_dir / "selected_model.pkl").open("wb") as file:
        pickle.dump(
            {
                "model": winning_spec.estimator,
                "vectorizer": vectorizer,
                "preprocess_text": "lowercase + whitespace normalization + punctuation removal",
                "text_column": TEXT_COLUMN,
                "target_column": TARGET_COLUMN,
                "selected_model": winning_name,
            },
            file,
        )

    print(f"Dataset: {len(df)} rows | development: {len(dev_idx)} | test: {len(test_idx)}")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected model: {winning_name}")
    print(f"Test accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"Test macro-F1: {test_metrics['test_macro_f1']:.4f}")
    print(f"Artifacts written to: {output_dir}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/college_complaints_v2.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/classification"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.data, arguments.output_dir, arguments.test_size, arguments.folds)
