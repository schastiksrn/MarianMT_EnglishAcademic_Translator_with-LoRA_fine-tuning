"""Paired bootstrap significance test between two translation systems.

Resamples test sentences with replacement, recomputes both systems on the same
sample, and reports how often the observed gap could arise by chance.

Usage:
    python -m src.significance --baseline results/baseline_marian/predictions.csv \
        --system results/lora/predictions.csv --out results/significance.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def corpus_scores(hypotheses: list[str], references: list[str]) -> dict:
    import sacrebleu

    return {
        "bleu": sacrebleu.corpus_bleu(hypotheses, [references]).score,
        "chrf": sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score,
    }


def bootstrap(
    baseline: list[str],
    system: list[str],
    references: list[str],
    n_boot: int = 1000,
    seed: int = 13,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(references)
    deltas = {"bleu": [], "chrf": []}

    for _ in range(n_boot):
        index = rng.integers(0, n, n)
        refs = [references[i] for i in index]
        base_scores = corpus_scores([baseline[i] for i in index], refs)
        system_scores = corpus_scores([system[i] for i in index], refs)
        for metric in deltas:
            deltas[metric].append(system_scores[metric] - base_scores[metric])

    summary = {"n_sentences": n, "n_boot": n_boot}
    for metric, values in deltas.items():
        array = np.asarray(values)
        summary[metric] = {
            "delta": round(float(array.mean()), 4),
            "ci95_low": round(float(np.percentile(array, 2.5)), 4),
            "ci95_high": round(float(np.percentile(array, 97.5)), 4),
            "p_system_not_better": round(float((array <= 0).mean()), 4),
        }
    return summary


def run(baseline_csv: str | Path, system_csv: str | Path, out_json: str | Path | None, n_boot: int, seed: int) -> dict:
    base = pd.read_csv(baseline_csv)
    system = pd.read_csv(system_csv)
    if len(base) != len(system):
        raise ValueError(f"jumlah baris berbeda: {len(base)} vs {len(system)}")
    if not base["source_en"].equals(system["source_en"]):
        raise ValueError("urutan kalimat sumber berbeda; kedua file harus dievaluasi pada test set yang sama")

    references = base["target_id"].tolist()
    point = {
        "baseline": corpus_scores(base["prediction"].tolist(), references),
        "system": corpus_scores(system["prediction"].tolist(), references),
    }
    result = {
        "point_estimate": {name: {key: round(value, 4) for key, value in scores.items()} for name, scores in point.items()},
        "bootstrap": bootstrap(
            base["prediction"].tolist(), system["prediction"].tolist(), references, n_boot, seed
        ),
    }

    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap test between two systems.")
    parser.add_argument("--baseline", default="results/baseline_marian/predictions.csv")
    parser.add_argument("--system", default="results/lora/predictions.csv")
    parser.add_argument("--out", default="results/significance.json")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    run(args.baseline, args.system, args.out, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
