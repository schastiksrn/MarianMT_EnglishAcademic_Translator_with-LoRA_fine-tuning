"""Measure terminology consistency of translation systems against the training corpus.

For each technical term seen during training, the expected Indonesian rendering is
taken from the training pairs. Terms that never appear in training (mostly new
acronyms) are scored by whether the acronym survives verbatim in the output.

Usage:
    python -m src.term_consistency --train data/processed/train.csv \
        --baseline results/baseline_marian/predictions.csv \
        --system results/lora/predictions.csv --out results/term_consistency.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

STOP_EN = set(
    "the a an of and or to in for on with by from as is are was were be been that this these those it its "
    "their our we study research paper results method using used can has have not at which than also such "
    "more between both each other into while there they based new two one three".split()
)
STOP_ID = set(
    "dan yang di ke dari untuk dengan pada ini itu adalah tidak dalam dapat akan oleh juga serta atau sebagai "
    "telah sudah lebih karena sehingga antar bagi saat secara para serta hal tersebut digunakan menggunakan "
    "penelitian ini hasil bahwa".split()
)
ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
WORD = re.compile(r"\b[a-z][a-z\-]{3,}\b")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def source_terms(text: str) -> tuple[set[str], set[str]]:
    acronyms = {match.lower() for match in ACRONYM.findall(str(text))}
    terms = set(acronyms)
    terms.update(word for word in WORD.findall(normalize(text)) if word not in STOP_EN)
    return terms, acronyms


def build_table(
    train: pd.DataFrame, min_count: int = 5, min_share: float = 0.3, max_share: float = 0.15
) -> dict[str, list[str]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    frequency: Counter = Counter()
    acronyms: set[str] = set()

    for source, target in zip(train["source_en"], train["target_id"]):
        terms, found_acronyms = source_terms(source)
        acronyms.update(found_acronyms)
        tokens = [w for w in normalize(target).split() if len(w) >= 3 and w not in STOP_ID]
        for term in terms:
            frequency[term] += 1
            counts[term].update(tokens)

    table: dict[str, list[str]] = {}
    for term, occurrences in frequency.items():
        if occurrences < min_count or occurrences / len(train) > max_share:
            # kata yang muncul di hampir semua abstrak bukan istilah, melainkan kosakata umum
            continue
        if term in acronyms:
            table[term] = [term]
            continue
        ranked = counts[term].most_common(3)
        if not ranked or ranked[0][1] / occurrences < min_share:
            continue
        table[term] = [word for word, _ in ranked]
    return table


def acronyms_in(series: pd.Series) -> set[str]:
    found: set[str] = set()
    for text in series:
        found.update(match.upper() for match in ACRONYM.findall(str(text)))
    return found


def score(
    predictions: pd.DataFrame,
    table: dict[str, list[str]],
    unseen_acronyms: set[str],
    acronym_terms: set[str],
) -> dict:
    acronym_seen_hits = acronym_seen_total = 0
    word_hits = word_total = 0
    unseen_hits = unseen_total = 0
    per_term: dict[str, list[int]] = defaultdict(list)

    for source, prediction in zip(predictions["source_en"], predictions["prediction"]):
        output = normalize(prediction)
        lowered_source = normalize(source)

        for term, gold in table.items():
            if term not in lowered_source:
                continue
            hit = int(gold[0] in output)
            if term in acronym_terms:
                acronym_seen_total += 1
                acronym_seen_hits += hit
            else:
                word_total += 1
                word_hits += hit
                per_term[term].append(hit)

        for acronym in unseen_acronyms:
            if acronym.lower() not in lowered_source:
                continue
            hit = acronym.lower() in output
            unseen_total += 1
            unseen_hits += int(hit)

    repeated = {term: hits for term, hits in per_term.items() if len(hits) >= 3}
    consistency = {term: sum(hits) / len(hits) for term, hits in repeated.items()}

    return {
        "acronym_seen_preservation": round(acronym_seen_hits / acronym_seen_total, 4) if acronym_seen_total else None,
        "acronym_seen_occurrences": acronym_seen_total,
        "word_term_accuracy": round(word_hits / word_total, 4) if word_total else None,
        "word_term_occurrences": word_total,
        "unseen_acronym_preservation": round(unseen_hits / unseen_total, 4) if unseen_total else None,
        "unseen_occurrences": unseen_total,
        "terms_with_three_or_more_occurrences": len(consistency),
        "mean_term_consistency": round(sum(consistency.values()) / len(consistency), 4) if consistency else None,
        "consistent_terms_above_0_8": sum(1 for value in consistency.values() if value >= 0.8),
    }


def run(
    train_csv: str | Path,
    baseline_csv: str | Path,
    system_csv: str | Path,
    out_json: str | Path | None = None,
    min_count: int = 5,
) -> dict:
    train = pd.read_csv(train_csv)
    baseline = pd.read_csv(baseline_csv)
    system = pd.read_csv(system_csv)
    if not baseline["source_en"].equals(system["source_en"]):
        raise ValueError("urutan kalimat sumber berbeda; kedua file harus dievaluasi pada test set yang sama")

    table = build_table(train, min_count=min_count)
    train_acronyms = acronyms_in(train["source_en"])
    test_acronyms = acronyms_in(system["source_en"])
    acronym_terms = {acronym.lower() for acronym in train_acronyms}
    unseen_acronyms = test_acronyms - train_acronyms

    result = {
        "phrase_table_size": len(table),
        "unseen_acronyms": sorted(unseen_acronyms),
        "baseline": score(baseline, table, unseen_acronyms, acronym_terms),
        "system": score(system, table, unseen_acronyms, acronym_terms),
    }

    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure technical term consistency of two translation systems.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--baseline", default="results/baseline_marian/predictions.csv")
    parser.add_argument("--system", default="results/lora/predictions.csv")
    parser.add_argument("--out", default="results/term_consistency.json")
    parser.add_argument("--min-count", type=int, default=5, help="minimum training occurrences for a term")
    args = parser.parse_args()

    run(args.train, args.baseline, args.system, args.out, args.min_count)


if __name__ == "__main__":
    main()
