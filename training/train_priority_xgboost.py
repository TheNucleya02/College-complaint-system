"""Train a reproducible XGBoost priority classifier on v2 complaints."""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
try:
    import shap
except ModuleNotFoundError:
    shap = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except ModuleNotFoundError:
    SentimentIntensityAnalyzer = None

SEED = 42
TEXT_COLUMN = "Description of the Complaint"
TARGET_COLUMN = "Priority"
URGENT_TERMS = ("urgent", "emergency", "immediately", "danger", "unsafe", "sick", "leak", "fire", "no water", "no electricity")
INFRA_TERMS = ("wifi", "water", "electricity", "hostel", "room", "canteen", "library", "bus", "washroom", "lab")


def normalize(text: str) -> str:
    return " ".join(str(text).lower().split())


def handcrafted_features(texts: list[str]) -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer() if SentimentIntensityAnalyzer is not None else None
    rows = []
    for text in texts:
        raw, clean = str(text), normalize(text)
        words = re.findall(r"\b\w+\b", raw)
        sentiment = analyzer.polarity_scores(raw) if analyzer is not None else {"neg": 0.0, "compound": 0.0}
        rows.append({
            "char_count": len(raw), "word_count": len(words), "exclamation_count": raw.count("!"),
            "caps_ratio": sum(word.isupper() and len(word) > 1 for word in words) / max(len(words), 1),
            "urgent_term_count": sum(term in clean for term in URGENT_TERMS),
            "infrastructure_term_count": sum(term in clean for term in INFRA_TERMS),
            "sentiment_negative": sentiment["neg"], "sentiment_compound": sentiment["compound"],
        })
    return pd.DataFrame(rows)


def build_features(vectorizer: TfidfVectorizer, texts: list[str], *, fit: bool) -> tuple[np.ndarray, list[str]]:
    hand = handcrafted_features(texts)
    tfidf = vectorizer.fit_transform([normalize(text) for text in texts]) if fit else vectorizer.transform([normalize(text) for text in texts])
    names = hand.columns.tolist() + [f"tfidf_{name}" for name in vectorizer.get_feature_names_out()]
    return np.hstack([hand.to_numpy(dtype=float), tfidf.toarray()]), names


def parameters(trial: optuna.Trial) -> dict[str, object]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 80, 250),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
    }


def run(data_path: Path, split_path: Path, output_dir: Path, trials: int, evaluate_test: bool) -> None:
    df = pd.read_csv(data_path)
    split = json.loads(split_path.read_text())
    development = df.iloc[split["development_indices"]].reset_index(drop=True)
    held_out_test = df.iloc[split["test_indices"]].reset_index(drop=True)
    encoder = LabelEncoder().fit(df[TARGET_COLUMN])
    labels = encoder.transform(development[TARGET_COLUMN])
    train_text, val_text, train_y, val_y = train_test_split(
        development[TEXT_COLUMN].tolist(), labels, test_size=0.125, random_state=SEED, stratify=labels
    )
    vectorizer = TfidfVectorizer(max_features=200, ngram_range=(1, 2), min_df=2)
    train_x, feature_names = build_features(vectorizer, train_text, fit=True)
    val_x, _ = build_features(vectorizer, val_text, fit=False)

    def objective(trial: optuna.Trial) -> float:
        model = xgb.XGBClassifier(
            **parameters(trial), objective="multi:softprob", num_class=len(encoder.classes_),
            eval_metric="mlogloss", random_state=SEED, n_jobs=1,
        )
        model.fit(train_x, train_y)
        return f1_score(val_y, model.predict(val_x), average="macro")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    output_dir.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(output_dir / "priority_optuna_trials.csv", index=False)

    all_dev_x, feature_names = build_features(vectorizer, development[TEXT_COLUMN].tolist(), fit=False)
    model = xgb.XGBClassifier(
        **study.best_params, objective="multi:softprob", num_class=len(encoder.classes_),
        eval_metric="mlogloss", random_state=SEED, n_jobs=1,
    )
    model.fit(all_dev_x, labels)
    importance = pd.DataFrame({"feature": feature_names, "gain": model.feature_importances_}).sort_values("gain", ascending=False)
    importance.to_csv(output_dir / "priority_feature_importance.csv", index=False)
    if shap is not None:
        shap_values = shap.TreeExplainer(model)(val_x)
        pd.DataFrame(np.abs(shap_values.values).mean(axis=(0, 2)), index=feature_names, columns=["mean_abs_shap"]).sort_values("mean_abs_shap", ascending=False).to_csv(output_dir / "priority_shap_summary.csv")

    summary: dict[str, object] = {"best_validation_macro_f1": study.best_value, "best_params": study.best_params, "test_evaluated": evaluate_test, "shap_summary_generated": shap is not None}
    if evaluate_test:
        test_y = encoder.transform(held_out_test[TARGET_COLUMN])
        test_x, _ = build_features(vectorizer, held_out_test[TEXT_COLUMN].tolist(), fit=False)
        test_pred = model.predict(test_x)
        summary.update({"test_accuracy": accuracy_score(test_y, test_pred), "test_macro_f1": f1_score(test_y, test_pred, average="macro")})
        pd.DataFrame(classification_report(test_y, test_pred, target_names=encoder.classes_, output_dict=True, zero_division=0)).T.to_csv(output_dir / "priority_test_report.csv")
    (output_dir / "priority_summary.json").write_text(json.dumps(summary, indent=2))
    with (output_dir / "priority_xgboost.pkl").open("wb") as file:
        pickle.dump({"model": model, "vectorizer": vectorizer, "label_encoder": encoder, "feature_names": feature_names}, file)
    print(f"Best validation macro-F1: {study.best_value:.4f}")
    print(f"Artifacts written to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/college_complaints_v2.csv"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/classification/split_indices.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/priority"))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    run(args.data, args.splits, args.output_dir, args.trials, args.evaluate_test)
