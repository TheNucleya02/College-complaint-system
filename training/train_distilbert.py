"""Fine-tune DistilBERT for complaint-category prediction on the v2 dataset."""

from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


TEXT_COLUMN = "Description of the Complaint"
TARGET_COLUMN = "Category"
SEED = 42


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def device_for_training() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalized_texts(series: pd.Series) -> list[str]:
    """Preserve punctuation and spelling variation for the transformer tokenizer."""
    return series.astype(str).str.replace(r"\s+", " ", regex=True).str.strip().tolist()


def make_dataset(tokenizer: AutoTokenizer, texts: list[str], labels: np.ndarray) -> TensorDataset:
    encoding = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    return TensorDataset(encoding["input_ids"], encoding["attention_mask"], torch.tensor(labels, dtype=torch.long))


def predict(model: AutoModelForSequenceClassification, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            targets.extend(labels.numpy())
    return np.array(predictions), np.array(targets)


def run(
    data_path: Path,
    split_path: Path,
    model_dir: Path,
    metrics_dir: Path,
    epochs: int,
    batch_size: int,
    evaluate_test: bool,
) -> None:
    set_seed()
    df = pd.read_csv(data_path)
    split = json.loads(split_path.read_text())
    development = df.iloc[split["development_indices"]].reset_index(drop=True)
    held_out_test = df.iloc[split["test_indices"]].reset_index(drop=True)

    encoder = LabelEncoder().fit(df[TARGET_COLUMN])
    development_labels = encoder.transform(development[TARGET_COLUMN])
    train_texts, validation_texts, train_labels, validation_labels = train_test_split(
        normalized_texts(development[TEXT_COLUMN]),
        development_labels,
        test_size=0.125,
        random_state=SEED,
        stratify=development_labels,
    )

    device = device_for_training()
    # The checkpoint is intentionally resolved from the local Hugging Face cache.
    # Download it once before running this script in an offline environment.
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
    id2label = {index: label for index, label in enumerate(encoder.classes_)}
    label2id = {label: index for index, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(encoder.classes_),
        id2label=id2label,
        label2id=label2id,
        local_files_only=True,
    ).to(device)

    train_loader = DataLoader(make_dataset(tokenizer, train_texts, train_labels), batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(make_dataset(tokenizer, validation_texts, validation_labels), batch_size=batch_size * 2)
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    loss_function = CrossEntropyLoss(label_smoothing=0.05)

    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    patience = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attention_mask, labels in train_loader:
            optimizer.zero_grad()
            logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        predictions, targets = predict(model, validation_loader, device)
        validation_f1 = f1_score(targets, predictions, average="macro")
        validation_accuracy = accuracy_score(targets, predictions)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_loader), "validation_accuracy": validation_accuracy, "validation_macro_f1": validation_f1})
        print(f"Epoch {epoch:02d} | loss {history[-1]['train_loss']:.4f} | val accuracy {validation_accuracy:.4f} | val macro-F1 {validation_f1:.4f}")

        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience == 3:
                print("Early stopping after three non-improving epochs.")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    with (model_dir / "label_encoder.pkl").open("wb") as file:
        pickle.dump(encoder, file)
    pd.DataFrame(history).to_csv(metrics_dir / "distilbert_history.csv", index=False)
    summary: dict[str, object] = {"best_validation_macro_f1": best_f1, "epochs_run": len(history), "device": str(device), "test_evaluated": evaluate_test}

    if evaluate_test:
        test_labels = encoder.transform(held_out_test[TARGET_COLUMN])
        test_loader = DataLoader(make_dataset(tokenizer, normalized_texts(held_out_test[TEXT_COLUMN]), test_labels), batch_size=batch_size * 2)
        test_predictions, test_targets = predict(model, test_loader, device)
        summary["test_accuracy"] = accuracy_score(test_targets, test_predictions)
        summary["test_macro_f1"] = f1_score(test_targets, test_predictions, average="macro")
        pd.DataFrame(classification_report(test_targets, test_predictions, target_names=encoder.classes_, output_dict=True, zero_division=0)).T.to_csv(
            metrics_dir / "distilbert_test_report.csv"
        )

    (metrics_dir / "distilbert_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Saved model to: {model_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/college_complaints_v2.csv"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/classification/split_indices.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/distilbert_v2_classifier"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/classification"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--evaluate-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data, args.splits, args.model_dir, args.metrics_dir, args.epochs, args.batch_size, args.evaluate_test)
