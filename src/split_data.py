"""Split the parallel corpus into train, validation, and test sets by paper id.

Splitting by paper keeps every sentence of one abstract in a single split; splitting
by row would leak near-identical wording from the same paper into the test set.

Usage:
    python -m src.split_data --in data/processed/parallel.csv --out-dir data/processed
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"paper_id", "source_en", "target_id"}


def split_by_paper(
    frame: pd.DataFrame,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 13,
) -> dict[str, pd.DataFrame]:
    papers = list(frame["paper_id"].drop_duplicates())
    random.Random(seed).shuffle(papers)

    n_papers = len(papers)
    n_test = max(1, round(n_papers * test_ratio))
    n_valid = max(1, round(n_papers * valid_ratio))
    if n_test + n_valid >= n_papers:
        raise ValueError(f"terlalu sedikit paper ({n_papers}) untuk rasio valid/test yang diminta")

    test_ids = set(papers[:n_test])
    valid_ids = set(papers[n_test : n_test + n_valid])
    train_ids = set(papers[n_test + n_valid :])

    splits = {
        "train": frame[frame["paper_id"].isin(train_ids)],
        "valid": frame[frame["paper_id"].isin(valid_ids)],
        "test": frame[frame["paper_id"].isin(test_ids)],
    }
    for name, part in splits.items():
        splits[name] = part.reset_index(drop=True)

    assigned = sum(len(part) for part in splits.values())
    if assigned != len(frame):
        raise ValueError(f"baris hilang saat split: {len(frame)} masuk, {assigned} keluar")
    return splits


def write_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        path = directory / f"{name}.csv"
        temp_path = path.with_name(path.name + ".tmp")
        frame.to_csv(temp_path, index=False, encoding="utf-8")
        temp_path.replace(path)


def run(
    corpus_csv: str | Path,
    out_dir: str | Path,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 13,
) -> dict[str, pd.DataFrame]:
    frame = pd.read_csv(corpus_csv)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"kolom wajib tidak ditemukan: {sorted(missing)}")

    splits = split_by_paper(frame, valid_ratio, test_ratio, seed)
    write_splits(splits, out_dir)

    for name, part in splits.items():
        print(f"split={name} | pairs={len(part)} | papers={part['paper_id'].nunique()}")
    print(f"written_to={Path(out_dir)}")
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Split the parallel corpus into train, validation, and test by paper id.")
    parser.add_argument("--in", dest="source", default="data/processed/parallel.csv", help="parallel corpus csv")
    parser.add_argument("--out-dir", dest="out_dir", default="data/processed", help="directory for train/valid/test csv")
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    run(args.source, args.out_dir, args.valid_ratio, args.test_ratio, args.seed)


if __name__ == "__main__":
    main()
