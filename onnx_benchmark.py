"""
ONNX Export + INT8 Quantization Benchmarks
===========================================
Benchmarks the distilbert_v2_classifier (complaint-category model) across four
inference backends:

  1. PyTorch FP32  — standard HuggingFace inference (baseline)
  2. PyTorch INT8  — dynamic quantization via torch.quantization.quantize_dynamic
  3. ONNX FP32     — torch.onnx.export → onnxruntime.InferenceSession (CPUExecutionProvider)
  4. ONNX INT8     — onnxruntime.quantization.quantize_dynamic applied to the ONNX graph

Metrics captured per backend
  • mean / p50 / p95 latency (ms per sample)
  • throughput (samples / second)
  • model file size (MB)
  • agreement % with PyTorch FP32 predictions
  • speedup ratio vs FP32 baseline

Outputs (saved to --output-dir, default artifacts/onnx_benchmarks/)
  • benchmark_results.csv   — full numeric table
  • benchmark_chart.png     — four-panel bar chart
  • *.onnx files            — exported model files (kept for reuse)
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.quantization

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Default sample sentences (used when the CSV dataset is absent / too small)
# ---------------------------------------------------------------------------
_FALLBACK_TEXTS: list[str] = [
    "The WiFi in the hostel is extremely slow and drops frequently during online classes.",
    "There is no hot water supply in the bathrooms since last week.",
    "The canteen food quality has deteriorated significantly and causes stomach issues.",
    "The library books are outdated and missing key reference materials for our course.",
    "The projector in room 204 has been broken for three weeks and no one has fixed it.",
    "There is a water leakage near the main entrance causing slippery floors.",
    "The college bus route 5 is consistently 30 minutes late every morning.",
    "The sports equipment in the gymnasium is damaged and unsafe to use.",
    "Power cuts are very frequent in the academic block every afternoon.",
    "The hostel warden is unresponsive to complaints about room maintenance.",
    "I cannot log into the student portal to access my exam schedule.",
    "The ATM on campus has been out of service for more than ten days.",
    "There are not enough parking spaces near the engineering department.",
    "The drinking water dispensers on floor 3 have been non-functional since Monday.",
    "My scholarship amount was deducted incorrectly from my fee statement.",
    "The examination hall air conditioning was not working during our final exam.",
    "The computer lab PCs run Windows XP and cannot run modern software.",
    "Street lights near the girls hostel are all broken creating a safety hazard.",
    "The printing facility in the library charges twice the advertised rate.",
    "Faculty members are frequently absent without any prior announcement.",
    "The elevator in block C has stopped working and is a major issue for disabled students.",
    "Garbage is not being collected regularly from the student residential area.",
    "The college website certificate has expired, causing browser security warnings.",
    "Classroom fans are not working and the room temperature is unbearable.",
    "Our batch has not received the promised industrial visit despite paying the fees.",
    "The volleyball court net is torn and the surface has uneven cracks.",
    "Fee receipts are not being issued after online payments, causing confusion.",
    "The college swimming pool has been closed for months with no explanation.",
    "Laboratory chemicals are stored improperly and there is a strong unpleasant smell.",
    "The college gate security is very lax and allows unauthorized entry at night.",
    "I urgently need a duplicate identity card as mine was stolen.",
    "The reading room chairs are broken and there are not enough seats during exam season.",
    "There is no proper ramp access for wheelchair users in the new academic block.",
    "The college placement cell has not updated job listings for over two months.",
    "Our project guide has not responded to any emails for the past four weeks.",
    "The mess food contains insects and is completely unacceptable quality.",
    "The internet in the research lab is throttled, making downloads impossibly slow.",
    "The fire extinguishers in the chemistry building are empty and not replaced.",
    "Campus roads are full of potholes causing damage to vehicles and injury risk.",
    "The student council room has been locked and unavailable for club activities.",
    "My original certificates submitted for verification have not been returned.",
    "Exam timetables are published too late leaving no preparation time.",
    "The college medical centre is closed on weekends when students need it most.",
    "Hostel rooms were allotted without respecting submitted preferences.",
    "The internship portal shows error 500 when trying to upload documents.",
    "The college app notifications are not working since the last update.",
    "There is no study room available for postgraduate students in the evening.",
    "The laboratory equipment is outdated and insufficient for the number of students.",
    "The college auditorium booking system is completely non-transparent.",
    "We have not received our mark sheets for the supplementary examinations yet.",
]


# ---------------------------------------------------------------------------
# Helper: load texts from dataset CSV or fall back to built-in samples
# ---------------------------------------------------------------------------
def load_texts(data_path: Path, n_samples: int) -> list[str]:
    TEXT_COL = "Description of the Complaint"
    if data_path.exists():
        try:
            df = pd.read_csv(data_path)
            if TEXT_COL in df.columns:
                texts = df[TEXT_COL].dropna().astype(str).tolist()
                if len(texts) >= n_samples:
                    rng = np.random.default_rng(42)
                    idx = rng.choice(len(texts), size=n_samples, replace=False)
                    return [texts[i] for i in idx]
                print(f"  [dataset] Only {len(texts)} samples found; using all of them.")
                return texts
        except Exception as exc:
            print(f"  [dataset] Could not read CSV ({exc}); using built-in samples.")
    else:
        print(f"  [dataset] {data_path} not found; using built-in samples.")

    # Use fallback, repeating if more samples are requested
    result: list[str] = []
    while len(result) < n_samples:
        result.extend(_FALLBACK_TEXTS)
    return result[:n_samples]


# ---------------------------------------------------------------------------
# ONNX Export
# ---------------------------------------------------------------------------
def export_to_onnx(model_dir: Path, onnx_path: Path, opset: int = 14) -> None:
    """Export a HuggingFace DistilBERT model to ONNX FP32."""
    import onnx
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"  Exporting ONNX FP32 to {onnx_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    ).eval()

    dummy_text = "This is a sample complaint for ONNX export."
    enc = tokenizer(dummy_text, return_tensors="pt", padding="max_length",
                    truncation=True, max_length=128)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (input_ids, attention_mask),
            str(onnx_path),
            opset_version=opset,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            do_constant_folding=True,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print(f"    OK ONNX graph validated (opset {opset})")


# ---------------------------------------------------------------------------
# ONNX INT8 Dynamic Quantization
# ---------------------------------------------------------------------------
def quantize_onnx_int8(onnx_fp32_path: Path, onnx_int8_path: Path) -> None:
    """Apply dynamic INT8 quantization to an ONNX model via onnxruntime.quantization."""
    from onnxruntime.quantization import quantize_dynamic, QuantType

    print(f"  Quantizing to INT8 -> {onnx_int8_path} ...")
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )
    print("    OK INT8 ONNX quantization complete")


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------
def _tokenize_batch(tokenizer, texts: list[str], device: torch.device) -> dict:
    enc = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items()}


def benchmark_pytorch_fp32(
    model_dir: Path,
    texts: list[str],
    n_warmup: int,
    n_runs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (latencies_ms, predictions_array)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    ).eval().to(device)

    latencies: list[float] = []
    preds_all: list[int] = []

    for i in range(n_warmup + n_runs):
        text = texts[i % len(texts)]
        enc = _tokenize_batch(tokenizer, [text], device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**enc).logits
        t1 = time.perf_counter()
        pred = int(torch.argmax(logits, dim=1).item())
        if i >= n_warmup:
            latencies.append((t1 - t0) * 1000.0)
            preds_all.append(pred)

    return np.array(latencies), np.array(preds_all)


def benchmark_pytorch_int8(
    model_dir: Path,
    texts: list[str],
    n_warmup: int,
    n_runs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (latencies_ms, predictions_array)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    ).eval()

    model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    ).to(device)

    latencies: list[float] = []
    preds_all: list[int] = []

    for i in range(n_warmup + n_runs):
        text = texts[i % len(texts)]
        enc = _tokenize_batch(tokenizer, [text], device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**enc).logits
        t1 = time.perf_counter()
        pred = int(torch.argmax(logits, dim=1).item())
        if i >= n_warmup:
            latencies.append((t1 - t0) * 1000.0)
            preds_all.append(pred)

    return np.array(latencies), np.array(preds_all)


def benchmark_onnx(
    onnx_path: Path,
    model_dir: Path,
    texts: list[str],
    n_warmup: int,
    n_runs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (latencies_ms, predictions_array)."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    latencies: list[float] = []
    preds_all: list[int] = []

    for i in range(n_warmup + n_runs):
        text = texts[i % len(texts)]
        enc = tokenizer(text, return_tensors="np", truncation=True,
                        padding="max_length", max_length=128)
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        t0 = time.perf_counter()
        outputs = sess.run(["logits"], feed)
        t1 = time.perf_counter()
        pred = int(np.argmax(outputs[0], axis=1)[0])
        if i >= n_warmup:
            latencies.append((t1 - t0) * 1000.0)
            preds_all.append(pred)

    return np.array(latencies), np.array(preds_all)


# ---------------------------------------------------------------------------
# Agreement metric
# ---------------------------------------------------------------------------
def agreement_pct(reference: np.ndarray, candidate: np.ndarray) -> float:
    n = min(len(reference), len(candidate))
    return float(np.mean(reference[:n] == candidate[:n])) * 100.0


# ---------------------------------------------------------------------------
# File size helper
# ---------------------------------------------------------------------------
def model_size_mb(path: Path) -> float:
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total / (1024 ** 2)
    return path.stat().st_size / (1024 ** 2)


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def save_chart(df: pd.DataFrame, output_dir: Path) -> None:
    backends = df["backend"].tolist()
    colors = ["#4C8EDA", "#F5A623", "#7ED321", "#D0021B"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "ONNX Export + INT8 Quantization — Benchmark Results\n"
        "Model: distilbert_v2_classifier (Complaint Category)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    fig.patch.set_facecolor("#0F1117")
    for ax in axes.flat:
        ax.set_facecolor("#1A1D27")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    def _bar(ax, col, title, unit, fmt=".2f"):
        bars = ax.bar(backends, df[col], color=colors, edgecolor="#333", width=0.55)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylabel(unit, fontsize=9)
        ax.set_xticks(range(len(backends)))
        ax.set_xticklabels(backends, rotation=15, ha="right", fontsize=8)
        ymax = df[col].max()
        for bar, val in zip(bars, df[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.02,
                f"{val:{fmt}}",
                ha="center", va="bottom", fontsize=8, color="white",
            )

    _bar(axes[0, 0], "mean_latency_ms", "Mean Latency", "ms")
    _bar(axes[0, 1], "throughput_sps", "Throughput", "samples / s", fmt=".1f")
    _bar(axes[1, 0], "model_size_mb", "Model Size on Disk", "MB", fmt=".1f")
    _bar(axes[1, 1], "agreement_pct", "Agreement vs FP32 Baseline", "%", fmt=".1f")

    plt.tight_layout()
    out = output_dir / "benchmark_chart.png"
    plt.savefig(str(out), dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  OK Chart saved -> {out}")


# ---------------------------------------------------------------------------
# Results table printer
# ---------------------------------------------------------------------------
def print_table(df: pd.DataFrame) -> None:
    col_w = [22, 14, 10, 10, 12, 16, 12]
    headers = ["Backend", "Mean (ms)", "P50 (ms)", "P95 (ms)",
               "SPS", "Size (MB)", "Agree %"]
    sep = "-" * sum(col_w)
    print(f"\n{sep}")
    header_row = "".join(h.ljust(w) for h, w in zip(headers, col_w))
    print(header_row)
    print(sep)
    for _, row in df.iterrows():
        speed = row["speedup_vs_fp32"]
        speed_str = f"  x{speed:.2f}" if speed != 1.0 else ""
        vals = [
            row["backend"],
            f"{row['mean_latency_ms']:.2f}{speed_str}",
            f"{row['p50_latency_ms']:.2f}",
            f"{row['p95_latency_ms']:.2f}",
            f"{row['throughput_sps']:.1f}",
            f"{row['model_size_mb']:.1f}",
            f"{row['agreement_pct']:.1f}%",
        ]
        print("".join(str(v).ljust(w) for v, w in zip(vals, col_w)))
    print(sep)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def run(
    model_dir: Path,
    output_dir: Path,
    texts: list[str],
    n_warmup: int,
    n_runs: int,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32_path = output_dir / "distilbert_v2_classifier_fp32.onnx"
    onnx_int8_path = output_dir / "distilbert_v2_classifier_int8.onnx"

    # 1. Export ONNX FP32
    print("\n[Step 1/5] Exporting model to ONNX FP32 ...")
    if not onnx_fp32_path.exists():
        export_to_onnx(model_dir, onnx_fp32_path, opset=14)
    else:
        print(f"  Reusing existing {onnx_fp32_path}")

    # 2. INT8 Quantize
    print("\n[Step 2/5] Quantizing ONNX model to INT8 ...")
    if not onnx_int8_path.exists():
        quantize_onnx_int8(onnx_fp32_path, onnx_int8_path)
    else:
        print(f"  Reusing existing {onnx_int8_path}")

    # 3. Benchmark PyTorch FP32 (reference)
    print(f"\n[Step 3/5] Benchmarking PyTorch FP32  ({n_warmup} warmup, {n_runs} timed) ...")
    lat_fp32, preds_fp32 = benchmark_pytorch_fp32(model_dir, texts, n_warmup, n_runs)

    # 4. Benchmark remaining backends
    print(f"\n[Step 4/5] Benchmarking remaining backends ...")

    print("  PyTorch INT8 ...")
    lat_pt_int8, preds_pt_int8 = benchmark_pytorch_int8(model_dir, texts, n_warmup, n_runs)

    print("  ONNX FP32 ...")
    lat_onnx_fp32, preds_onnx_fp32 = benchmark_onnx(
        onnx_fp32_path, model_dir, texts, n_warmup, n_runs
    )

    print("  ONNX INT8 ...")
    lat_onnx_int8, preds_onnx_int8 = benchmark_onnx(
        onnx_int8_path, model_dir, texts, n_warmup, n_runs
    )

    # 5. Assemble results
    print("\n[Step 5/5] Assembling results ...")
    fp32_mean = float(np.mean(lat_fp32))

    def _row(name: str, lats: np.ndarray, preds: np.ndarray, size_path: Path) -> dict:
        mean_lat = float(np.mean(lats))
        return {
            "backend": name,
            "mean_latency_ms": round(mean_lat, 4),
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 4),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 4),
            "throughput_sps": round(1000.0 / mean_lat, 2),
            "model_size_mb": round(model_size_mb(size_path), 2),
            "agreement_pct": round(agreement_pct(preds_fp32, preds), 2),
            "speedup_vs_fp32": round(fp32_mean / mean_lat, 3),
            "n_runs": n_runs,
        }

    records = [
        _row("PyTorch FP32",  lat_fp32,       preds_fp32,       model_dir),
        _row("PyTorch INT8",  lat_pt_int8,    preds_pt_int8,    model_dir),
        _row("ONNX FP32",     lat_onnx_fp32,  preds_onnx_fp32,  onnx_fp32_path),
        _row("ONNX INT8",     lat_onnx_int8,  preds_onnx_int8,  onnx_int8_path),
    ]
    df = pd.DataFrame(records)

    csv_out = output_dir / "benchmark_results.csv"
    df.to_csv(str(csv_out), index=False)
    print(f"  OK Results saved -> {csv_out}")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/distilbert_v2_classifier"),
        help="Path to the DistilBERT classifier directory (default: models/distilbert_v2_classifier)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/onnx_benchmarks"),
        help="Directory to write all outputs (default: artifacts/onnx_benchmarks)",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/college_complaints_v2.csv"),
        help="Optional CSV dataset to draw benchmark samples from",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=100,
        help="Number of sample texts to use for benchmarking (default: 100)",
    )
    p.add_argument(
        "--n-warmup",
        type=int,
        default=5,
        help="Warmup iterations before timing (default: 5)",
    )
    p.add_argument(
        "--n-runs",
        type=int,
        default=50,
        help="Timed iterations per backend (default: 50)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  ONNX Export + INT8 Quantization Benchmarks")
    print("  College Complaint System - Category Classifier")
    print("=" * 60)
    print(f"  Model dir : {args.model_dir}")
    print(f"  Output dir: {args.output_dir}")
    print(f"  Dataset   : {args.data}")
    print(f"  Samples   : {args.n_samples}  |  Warmup: {args.n_warmup}  |  Runs: {args.n_runs}")

    if not args.model_dir.exists():
        raise SystemExit(
            f"\nModel directory not found: {args.model_dir}\n"
            "  Run training/train_distilbert.py first to produce the model."
        )

    print("\n[Data] Loading benchmark texts ...")
    texts = load_texts(args.data, args.n_samples)
    print(f"  OK Using {len(texts)} samples")

    results_df = run(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        texts=texts,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
    )

    print_table(results_df)

    print("\n[Chart] Generating comparison chart ...")
    save_chart(results_df, args.output_dir)

    print("\n" + "=" * 60)
    print("  Benchmark complete!")
    print(f"  Results -> {args.output_dir}/benchmark_results.csv")
    print(f"  Chart   -> {args.output_dir}/benchmark_chart.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
