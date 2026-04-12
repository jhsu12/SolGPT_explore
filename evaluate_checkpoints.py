#!/usr/bin/env python3
import argparse
import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
from transformers import GPT2Tokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Folder label mapping based on Evaluation_Dataset parent folder names.
FOLDER_TO_VULN = {
    "reentrancy (RE)": "reentrancy",
    "timestamp dependency (TP)": "timestamp",
    "dangerous delegatecall (DE)": "delegatecall",
    "integer overflow (OF)": "integeroverflow",
    "block number dependency (BN)": "blocknumber",
    "ether frozen (EF)": "etherfrozen",
    "ether strict equality (SE)": "etherequality",
    "unchecked external call (UC)": "uncheckedexternalcall",
}

# JSONL category mapping. Keys are normalized category strings.
CATEGORY_TO_VULN = {
    "reentrancy": "reentrancy",
    "timestamp": "timestamp",
    "timestamp_dependency": "timestamp",
    "delegatecall": "delegatecall",
    "dangerous_delegatecall": "delegatecall",
    "integeroverflow": "integeroverflow",
    "integer_overflow": "integeroverflow",
    "blocknumber": "blocknumber",
    "block_number_dependency": "blocknumber",
    "etherfrozen": "etherfrozen",
    "ether_frozen": "etherfrozen",
    "etherequality": "etherequality",
    "ether_strict_equality": "etherequality",
    "uncheckedexternalcall": "uncheckedexternalcall",
    "unchecked_external_call": "uncheckedexternalcall",
}

TARGET_VULNS = ["reentrancy", "timestamp", "delegatecall", "integeroverflow"]


@dataclass
class EvalResult:
    model_path: str
    target_vuln: str
    samples: int
    positives: int
    negatives: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float


def infer_vuln_from_model_name(model_path: str) -> str:
    name = os.path.basename(model_path).lower()
    for key in TARGET_VULNS:
        if name.startswith(key + "_") or key in name:
            return key
    raise ValueError(
        f"Could not infer vulnerability from model filename: {model_path}. "
        f"Please pass --target-vuln explicitly."
    )


def collect_dataset(
    eval_root: str, target_vuln: str
) -> Tuple[List[str], List[int], Dict[str, int]]:
    if os.path.isfile(eval_root) and eval_root.lower().endswith(".jsonl"):
        return collect_dataset_from_jsonl(eval_root, target_vuln)

    texts: List[str] = []
    labels: List[int] = []
    folder_counts: Dict[str, int] = {}

    for folder in sorted(os.listdir(eval_root)):
        folder_path = os.path.join(eval_root, folder)
        if not os.path.isdir(folder_path):
            continue
        if folder.startswith("."):
            continue

        folder_vuln = FOLDER_TO_VULN.get(folder)
        if folder_vuln is None:
            continue

        y = 1 if folder_vuln == target_vuln else 0
        count = 0
        for fname in os.listdir(folder_path):
            if not fname.endswith(".sol"):
                continue
            fpath = os.path.join(folder_path, fname)
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
            labels.append(y)
            count += 1

        folder_counts[folder] = count

    return texts, labels, folder_counts


def normalize_category(category: str) -> str:
    return category.strip().lower().replace("-", "_").replace(" ", "_")


def collect_dataset_from_jsonl(
    jsonl_path: str,
    target_vuln: str,
) -> Tuple[List[str], List[int], Dict[str, int]]:
    texts: List[str] = []
    labels: List[int] = []
    category_counts: Dict[str, int] = {}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {line_idx} in {jsonl_path}: {e}"
                )

            raw_category = str(row.get("category", "")).strip()
            if not raw_category:
                continue

            normalized = normalize_category(raw_category)
            mapped_vuln = CATEGORY_TO_VULN.get(normalized)
            if mapped_vuln is None:
                # Ignore unsupported categories while tracking their frequency.
                category_counts[f"UNMAPPED::{raw_category}"] = (
                    category_counts.get(f"UNMAPPED::{raw_category}", 0) + 1
                )
                continue

            code = row.get("code_snippet")
            if not isinstance(code, str) or not code.strip():
                continue

            texts.append(code)
            labels.append(1 if mapped_vuln == target_vuln else 0)
            category_counts[raw_category] = category_counts.get(raw_category, 0) + 1

    if texts and sum(labels) == 0:
        print(
            f"[WARN] No positive samples found for target_vuln='{target_vuln}' "
            f"in JSONL dataset: {jsonl_path}"
        )

    return texts, labels, category_counts


def safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def evaluate_single_model(
    model_path: str,
    target_vuln: str,
    eval_root: str,
    tokenizer_name_or_path: str,
    batch_size: int,
) -> EvalResult:
    texts, labels, source_counts = collect_dataset(eval_root, target_vuln)
    if not texts:
        raise RuntimeError(f"No usable evaluation samples found in {eval_root}")

    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.to(DEVICE)
    model.eval()

    preds: List[int] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            X = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            X = {k: v.to(DEVICE) for k, v in X.items()}
            logits = model(**X).logits
            batch_preds = torch.argmax(logits, dim=1).detach().cpu().tolist()
            preds.extend(batch_preds)

    tp = tn = fp = fn = 0
    for y, p in zip(labels, preds):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 0:
            tn += 1
        elif y == 0 and p == 1:
            fp += 1
        else:
            fn += 1

    total = len(labels)
    positives = sum(labels)
    negatives = total - positives

    accuracy = safe_div(tp + tn, total)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    print("-" * 80)
    print(f"Model: {model_path}")
    print(f"Target vulnerability: {target_vuln}")
    print(f"Dataset size: {total} (pos={positives}, neg={negatives})")
    print("Source counts used:")
    for source_name, c in source_counts.items():
        print(f"  {source_name}: {c}")
    print("Metrics:")
    print(f"  Accuracy : {accuracy:.6f}")
    print(f"  Precision: {precision:.6f}")
    print(f"  Recall   : {recall:.6f}")
    print(f"  F1       : {f1:.6f}")

    return EvalResult(
        model_path=model_path,
        target_vuln=target_vuln,
        samples=total,
        positives=positives,
        negatives=negatives,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def discover_models_from_dir(model_dir: str) -> List[str]:
    out = []
    for name in sorted(os.listdir(model_dir)):
        if name.endswith(".pt"):
            out.append(os.path.join(model_dir, name))
    return out


def pick_best_by_filename_score(model_paths: List[str]) -> Dict[str, str]:
    best: Dict[str, Tuple[float, str]] = {}
    for p in model_paths:
        name = os.path.basename(p)
        vuln = None
        for key in TARGET_VULNS:
            if name.startswith(key + "_"):
                vuln = key
                break
        if vuln is None:
            continue

        try:
            score_str = name[:-3].split("_")[-1]
            score = float(score_str)
        except Exception:
            continue

        prev = best.get(vuln)
        if prev is None or score > prev[0]:
            best[vuln] = (score, p)

    return {k: v[1] for k, v in best.items()}


def write_csv(results: List[EvalResult], out_csv: str) -> None:
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model_path",
                "target_vuln",
                "samples",
                "positives",
                "negatives",
                "tp",
                "tn",
                "fp",
                "fn",
                "accuracy",
                "precision",
                "recall",
                "f1",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.model_path,
                    r.target_vuln,
                    r.samples,
                    r.positives,
                    r.negatives,
                    r.tp,
                    r.tn,
                    r.fp,
                    r.fn,
                    f"{r.accuracy:.6f}",
                    f"{r.precision:.6f}",
                    f"{r.recall:.6f}",
                    f"{r.f1:.6f}",
                ]
            )


def write_log(
    results: List[EvalResult], out_log: str, args: argparse.Namespace
) -> None:
    out_dir = os.path.dirname(out_log)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    lines: List[str] = []
    lines.append("=" * 80)
    lines.append("Evaluation Report")
    lines.append("=" * 80)
    lines.append(f"device={DEVICE}")
    lines.append(f"eval_root={args.eval_root}")
    lines.append(f"tokenizer={args.tokenizer}")
    lines.append(f"batch_size={args.batch_size}")
    lines.append("")
    for r in results:
        lines.append("-" * 80)
        lines.append(f"model={r.model_path}")
        lines.append(f"target_vuln={r.target_vuln}")
        lines.append(
            f"samples={r.samples} positives={r.positives} negatives={r.negatives} "
            f"tp={r.tp} tn={r.tn} fp={r.fp} fn={r.fn}"
        )
        lines.append(
            f"accuracy={r.accuracy:.6f} precision={r.precision:.6f} "
            f"recall={r.recall:.6f} f1={r.f1:.6f}"
        )
    lines.append("")
    lines.append("Summary")
    for r in results:
        lines.append(
            f"{r.target_vuln:16s} "
            f"F1={r.f1:.6f} "
            f"Acc={r.accuracy:.6f} "
            f"Prec={r.precision:.6f} "
            f"Rec={r.recall:.6f} "
            f"Model={os.path.basename(r.model_path)}"
        )

    with open(out_log, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_metrics(results: List[EvalResult], out_plot: str) -> None:
    out_dir = os.path.dirname(out_plot)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    labels = [
        f"{r.target_vuln}\n{os.path.basename(r.model_path)[:24]}" for r in results
    ]
    metrics = {
        "accuracy": [r.accuracy for r in results],
        "precision": [r.precision for r in results],
        "recall": [r.recall for r in results],
        "f1": [r.f1 for r in results],
    }

    x = list(range(len(labels)))
    width = 0.2

    plt.figure(figsize=(max(10, 2.2 * len(labels)), 6))
    for idx, (metric_name, values) in enumerate(metrics.items()):
        offsets = [v + (idx - 1.5) * width for v in x]
        plt.bar(offsets, values, width=width, label=metric_name)

    plt.ylim(0.0, 1.0)
    plt.ylabel("Score")
    plt.title("Evaluation Metrics per Model")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_plot, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved .pt vulnerability classifiers on Evaluation_Dataset"
    )
    parser.add_argument(
        "--eval-root",
        default="Evaluation_Dataset",
        help="Path to Evaluation_Dataset directory or a .jsonl evaluation file",
    )
    parser.add_argument(
        "--tokenizer",
        default="microsoft/CodeGPT-small-java-adaptedGPT2",
        help="Tokenizer name or local path",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--models",
        nargs="*",
        default=[],
        help="One or more .pt model paths",
    )
    parser.add_argument(
        "--target-vuln",
        default="",
        help="Force one target vulnerability for all --models",
    )
    parser.add_argument(
        "--model-dir",
        default="checkpoint/for_dachuang",
        help="Directory containing .pt files",
    )
    parser.add_argument(
        "--best-per-vuln",
        action="store_true",
        help="Auto-pick best filename-score model per vuln from --model-dir",
    )
    parser.add_argument(
        "--out-csv",
        default="",
        help="Optional output CSV path",
    )
    parser.add_argument(
        "--out-log",
        default="",
        help="Optional output log path (.log)",
    )
    parser.add_argument(
        "--out-plot",
        default="",
        help="Optional output plot path (.png)",
    )

    args = parser.parse_args()

    model_paths: List[str] = list(args.models)

    if args.best_per_vuln:
        all_models = discover_models_from_dir(args.model_dir)
        best = pick_best_by_filename_score(all_models)
        model_paths.extend(best.values())

    if not model_paths:
        raise ValueError(
            "No models to evaluate. Pass --models ... or use --best-per-vuln."
        )

    model_paths = list(dict.fromkeys(model_paths))

    print(f"Using device: {DEVICE}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Evaluation root: {args.eval_root}")

    results: List[EvalResult] = []
    for mp in model_paths:
        target_vuln = args.target_vuln or infer_vuln_from_model_name(mp)
        res = evaluate_single_model(
            model_path=mp,
            target_vuln=target_vuln,
            eval_root=args.eval_root,
            tokenizer_name_or_path=args.tokenizer,
            batch_size=args.batch_size,
        )
        results.append(res)

    print("=" * 80)
    print("Summary")
    for r in results:
        print(
            f"{r.target_vuln:16s} "
            f"F1={r.f1:.6f} "
            f"Acc={r.accuracy:.6f} "
            f"Prec={r.precision:.6f} "
            f"Rec={r.recall:.6f} "
            f"Model={os.path.basename(r.model_path)}"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = args.out_csv or f"logs/eval/eval_results_{ts}.csv"
    out_log = args.out_log or f"logs/eval/eval_results_{ts}.log"
    out_plot = args.out_plot or f"logs/eval/eval_results_{ts}.png"

    write_csv(results, out_csv)
    write_log(results, out_log, args)
    plot_metrics(results, out_plot)
    print(f"Saved results to: {out_csv}")
    print(f"Saved log to: {out_log}")
    print(f"Saved plot to: {out_plot}")


if __name__ == "__main__":
    main()
