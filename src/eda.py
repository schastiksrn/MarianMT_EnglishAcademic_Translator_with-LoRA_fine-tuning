"""Exploratory data analysis for the parallel EN-ID corpus.

Recomputes the descriptive numbers quoted in the presentation directly from
`data/raw/abstracts.csv` and `data/processed/*.csv`, so every figure can be
traced back to a script instead of an ad-hoc notebook cell.

Definitions used throughout:
- token: lowercase alphabetic run `[a-z]+`
- OOV: share of test token occurrences absent from the train vocabulary
- JSD: Jensen-Shannon divergence (base 2) between train and test token frequencies
- acronym: uppercase token of 2-6 letters, case-sensitive, counted per unique form
- cliche: sentence containing one of the listed formulaic phrases (case-insensitive)
- similarity: cosine between a paper's TF-IDF vector and the mean train-paper vector

Usage:
    python -m src.eda --processed-dir data/processed --raw data/raw/abstracts.csv --out results/eda.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_RE = re.compile(r"[a-z]+")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")

ID_CLICHE = ("penelitian ini", "hasil penelitian", "tujuan penelitian")
EN_CLICHE = ("this research", "aim of this", "purpose of this")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def token_counts(series: pd.Series) -> Counter:
    counts: Counter = Counter()
    for text in series.astype(str):
        counts.update(tokenize(text))
    return counts


def oov_rate(reference: Counter, target: Counter) -> float:
    total = sum(target.values())
    if total == 0:
        return 0.0
    unseen = sum(count for token, count in target.items() if token not in reference)
    return unseen / total


def jensen_shannon(reference: Counter, target: Counter) -> float:
    vocabulary = sorted(set(reference) | set(target))
    p = np.array([reference.get(token, 0) for token in vocabulary], dtype=float)
    q = np.array([target.get(token, 0) for token in vocabulary], dtype=float)
    p /= p.sum()
    q /= q.sum()
    middle = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, middle) + 0.5 * kl(q, middle)


def acronym_stats(train_texts: pd.Series, test_texts: pd.Series) -> dict:
    train_acronyms: set[str] = set()
    for text in train_texts.astype(str):
        train_acronyms.update(ACRONYM_RE.findall(text))
    test_acronyms: set[str] = set()
    for text in test_texts.astype(str):
        test_acronyms.update(ACRONYM_RE.findall(text))

    unseen = sorted(acronym for acronym in test_acronyms if acronym not in train_acronyms)
    seen = len(test_acronyms) - len(unseen)
    return {
        "test_unique": len(test_acronyms),
        "seen": seen,
        "unseen": len(unseen),
        "seen_share": round(seen / len(test_acronyms), 4) if test_acronyms else 0.0,
        "unseen_list": unseen,
    }


def cliche_share(series: pd.Series, phrases: tuple[str, ...]) -> float:
    lowered = series.astype(str).str.lower()
    hits = lowered.apply(lambda text: any(phrase in text for phrase in phrases))
    return float(hits.mean())


def sentence_length_summary(series: pd.Series) -> dict:
    lengths = series.astype(str).map(lambda text: len(tokenize(text)))
    return {
        "mean": round(float(lengths.mean()), 2),
        "median": round(float(lengths.median()), 2),
        "p90": round(float(lengths.quantile(0.9)), 2),
        "max": int(lengths.max()),
    }


def paper_similarity(train: pd.DataFrame, frame: pd.DataFrame, column: str) -> pd.Series:
    """TF-IDF is fit on train papers only; every paper is compared to the train centroid."""
    train_docs = train.groupby("paper_id")[column].apply(lambda values: " ".join(values.astype(str)))
    docs = frame.groupby("paper_id")[column].apply(lambda values: " ".join(values.astype(str)))

    vectorizer = TfidfVectorizer()
    train_vectors = vectorizer.fit_transform(train_docs)
    vectors = vectorizer.transform(docs)

    centroid = np.asarray(train_vectors.mean(axis=0)).ravel()
    dense = vectors.toarray()
    norms = np.linalg.norm(dense, axis=1) * np.linalg.norm(centroid) + 1e-12
    return pd.Series((dense @ centroid) / norms, index=docs.index)


def similarity_summary(similarity: pd.Series, titles: pd.Series, lowest: int = 5) -> dict:
    bottom = similarity.nsmallest(lowest)
    return {
        "min": round(float(similarity.min()), 4),
        "median": round(float(similarity.median()), 4),
        "max": round(float(similarity.max()), 4),
        "lowest": [
            {
                "paper_id": int(paper_id),
                "title": str(titles.get(paper_id, "")),
                "similarity": round(float(value), 4),
            }
            for paper_id, value in bottom.items()
        ],
    }


def split_integrity(splits: dict[str, pd.DataFrame]) -> dict:
    names = list(splits)
    paper_overlap = {}
    sentence_overlap = {}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            key = f"{first}_{second}"
            paper_overlap[key] = len(set(splits[first]["paper_id"]) & set(splits[second]["paper_id"]))
            sentence_overlap[key] = len(set(splits[first]["source_en"]) & set(splits[second]["source_en"]))
    return {"paper_overlap": paper_overlap, "sentence_overlap": sentence_overlap}


def compute(raw_csv: str | Path, processed_dir: str | Path) -> dict:
    processed = Path(processed_dir)
    raw = pd.read_csv(raw_csv)
    parallel = pd.read_csv(processed / "parallel.csv")
    splits = {
        name: pd.read_csv(processed / f"{name}.csv") for name in ("train", "valid", "test")
    }
    train, test = splits["train"], splits["test"]
    all_rows = pd.concat([splits["train"], splits["valid"], splits["test"]], ignore_index=True)

    ok_raw = raw[raw["status"].astype(str).eq("ok")]
    years = ok_raw["tahun"].astype(int).value_counts().sort_index()
    titles = raw.drop_duplicates("paper_id").set_index("paper_id")["judul"]

    train_counts = {column: token_counts(train[column]) for column in ("source_en", "target_id")}
    test_counts = {column: token_counts(test[column]) for column in ("source_en", "target_id")}

    similarity = {
        column: paper_similarity(train, all_rows, column) for column in ("source_en", "target_id")
    }
    alignment = parallel["align_score"].astype(float)

    result = {
        "corpus": {
            "raw_rows": int(len(raw)),
            "raw_ok": int(len(ok_raw)),
            "pairs": int(len(parallel)),
            "papers": int(parallel["paper_id"].nunique()),
            "identical_pairs": int((parallel["source_en"] == parallel["target_id"]).sum()),
            "splits": {
                name: {"pairs": int(len(part)), "papers": int(part["paper_id"].nunique())}
                for name, part in splits.items()
            },
            "years": {str(year): int(count) for year, count in years.items()},
        },
        "sentence_length": {
            "en": sentence_length_summary(all_rows["source_en"]),
            "id": sentence_length_summary(all_rows["target_id"]),
        },
        "alignment": {
            "min": round(float(alignment.min()), 4),
            "median": round(float(alignment.median()), 4),
            "mean": round(float(alignment.mean()), 4),
        },
        "oov": {
            "en": round(oov_rate(train_counts["source_en"], test_counts["source_en"]), 4),
            "id": round(oov_rate(train_counts["target_id"], test_counts["target_id"]), 4),
        },
        "jsd": {
            "en": round(jensen_shannon(train_counts["source_en"], test_counts["source_en"]), 4),
            "id": round(jensen_shannon(train_counts["target_id"], test_counts["target_id"]), 4),
        },
        "acronyms": acronym_stats(train["source_en"], test["source_en"]),
        "cliche": {
            "id": round(cliche_share(all_rows["target_id"], ID_CLICHE), 4),
            "en": round(cliche_share(all_rows["source_en"], EN_CLICHE), 4),
        },
        "similarity": {
            "en": similarity_summary(similarity["source_en"], titles),
            "id": similarity_summary(similarity["target_id"], titles),
            "spearman": round(
                float(spearmanr(similarity["source_en"], similarity["target_id"]).statistic), 4
            ),
        },
        "split_check": split_integrity(splits),
    }
    return result


def run(raw_csv: str | Path, processed_dir: str | Path, out_json: str | Path) -> dict:
    result = compute(raw_csv, processed_dir)

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    corpus = result["corpus"]
    print(f"raw_rows={corpus['raw_rows']} | raw_ok={corpus['raw_ok']}")
    print(f"pairs={corpus['pairs']} | papers={corpus['papers']}")
    for name, part in corpus["splits"].items():
        print(f"split={name} | pairs={part['pairs']} | papers={part['papers']}")
    print(f"oov_en={result['oov']['en']:.4f} | oov_id={result['oov']['id']:.4f}")
    print(f"jsd_en={result['jsd']['en']:.4f} | jsd_id={result['jsd']['id']:.4f}")
    acronyms = result["acronyms"]
    print(
        f"acronyms_test={acronyms['test_unique']} | seen={acronyms['seen']} "
        f"| unseen={acronyms['unseen']} | seen_share={acronyms['seen_share']:.4f}"
    )
    print(f"cliche_id={result['cliche']['id']:.4f} | cliche_en={result['cliche']['en']:.4f}")
    for side in ("en", "id"):
        summary = result["similarity"][side]
        print(
            f"similarity_{side}=min {summary['min']:.4f} | median {summary['median']:.4f} "
            f"| max {summary['max']:.4f}"
        )
    print(f"similarity_spearman={result['similarity']['spearman']:.4f}")
    print(f"written_to={out_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory data analysis for the parallel corpus.")
    parser.add_argument("--raw", default="data/raw/abstracts.csv", help="raw abstracts csv")
    parser.add_argument("--processed-dir", dest="processed_dir", default="data/processed", help="directory with parallel/split csv")
    parser.add_argument("--out", default="results/eda.json", help="output json")
    args = parser.parse_args()

    run(args.raw, args.processed_dir, args.out)


if __name__ == "__main__":
    main()
