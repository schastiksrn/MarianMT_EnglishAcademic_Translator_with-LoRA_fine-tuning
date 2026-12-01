"""Evaluate a translation model on a sentence-level parallel test set.

Usage:
    python -m src.evaluate --test data/processed/test.csv \
        --model Helsinki-NLP/opus-mt-en-id --out results/baseline_marian
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import sacrebleu
import torch

REQUIRED_COLUMNS = {"source_en", "target_id"}


def load_test_set(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"kolom wajib tidak ditemukan: {sorted(missing)}")

    df = df.dropna(subset=["source_en", "target_id"]).copy()
    df["source_en"] = df["source_en"].astype(str).str.strip()
    df["target_id"] = df["target_id"].astype(str).str.strip()
    df = df[(df["source_en"].str.len() > 0) & (df["target_id"].str.len() > 0)]
    df = df.drop_duplicates(subset=["source_en", "target_id"])
    return df.reset_index(drop=True)


def compute_metrics(predictions: list[str], references: list[str]) -> dict:
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2)
    return {
        "n_sentences": len(predictions),
        "bleu": round(bleu.score, 4),
        "chrf": round(chrf.score, 4),
    }


def compute_comet(predictions: list[str], sources: list[str], references: list[str]) -> dict:
    """Returns an empty dict when unbabel-comet is not installed."""
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        return {}

    model_path = download_model("Unbabel/wmt22-comet-da")
    model = load_from_checkpoint(model_path)
    data = [
        {"src": s, "mt": p, "ref": r}
        for s, p, r in zip(sources, predictions, references)
    ]
    output = model.predict(
        data,
        batch_size=8,
        gpus=1 if torch.cuda.is_available() else 0,
        progress_bar=False,
    )
    score = output["system_score"] if isinstance(output, dict) else output.system_score
    return {"comet": round(float(score), 4)}


def run_evaluation(translator, test_csv: str | Path, out_dir: str | Path, with_comet: bool = False) -> dict:
    df = load_test_set(test_csv)
    predictions = translator.translate_sentences(df["source_en"].tolist())

    references = df["target_id"].tolist()
    sources = df["source_en"].tolist()

    metrics = compute_metrics(predictions, references)
    if with_comet:
        metrics.update(compute_comet(predictions, sources, references))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    result_df = df.copy()
    result_df["prediction"] = predictions
    result_df.to_csv(out_path / "predictions.csv", index=False, encoding="utf-8")

    with open(out_path / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"predictions saved to {out_path / 'predictions.csv'}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a translation model on a parallel test set.")
    parser.add_argument("--test", required=True, help="path to test csv with source_en and target_id")
    parser.add_argument("--model", required=True, help="hub id or local checkpoint directory")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory to load on top of --model")
    parser.add_argument("--out", required=True, help="output directory for predictions and metrics")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N rows")
    parser.add_argument("--comet", action="store_true", help="also compute COMET (needs unbabel-comet)")
    args = parser.parse_args()

    from src.translator import MarianTranslator

    test_csv = args.test
    if args.limit:
        limited = Path(args.out) / "_test_limited.csv"
        limited.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(test_csv).head(args.limit).to_csv(limited, index=False, encoding="utf-8")
        test_csv = str(limited)

    translator = MarianTranslator(args.model, adapter_dir=args.adapter)
    run_evaluation(translator, test_csv, args.out, with_comet=args.comet)

if __name__ == "__main__":
    main()
