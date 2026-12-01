"""Build a sentence-level English-Indonesian parallel corpus from bilingual abstracts.

Usage:
    python -m src.build_corpus --in data/raw/abstracts.csv \
        --out data/processed/parallel.csv --aligner length
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"paper_id", "status", "source_en", "target_id"}
MAX_SENTENCES = 40
GAP_COST = 1.0
MOVES = ((1, 1), (1, 2), (2, 1), (1, 0), (0, 1))

_LABSE = None
_NLP = None


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("\u00ad", "")).strip()


def split_english(text: str) -> list[str]:
    import pysbd

    segmenter = pysbd.Segmenter(language="en", clean=False)
    return [s.strip() for s in segmenter.segment(normalize(text)) if s.strip()]


def split_indonesian(text: str) -> list[str]:
    global _NLP
    if _NLP is None:
        import spacy

        # spaCy tidak merilis model id_*, jadi batas kalimat memakai aturan tanda baca
        _NLP = spacy.blank("id")
        _NLP.add_pipe("sentencizer")
    doc = _NLP(normalize(text))
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def length_group_cost(source: list[str], target: list[str]):
    def cost(i0: int, i1: int, j0: int, j1: int) -> float:
        left = " ".join(source[i0:i1])
        right = " ".join(target[j0:j1])
        return abs(len(left) - len(right)) / max(len(left) + len(right), 1)

    return cost


def labse_group_cost(source: list[str], target: list[str]):
    global _LABSE
    if _LABSE is None:
        from sentence_transformers import SentenceTransformer

        _LABSE = SentenceTransformer("sentence-transformers/LaBSE")
    embeddings = _LABSE.encode(
        source + target, normalize_embeddings=True, batch_size=64, show_progress_bar=False
    )
    left, right = embeddings[: len(source)], embeddings[len(source) :]
    matrix = [[1.0 - float(a @ b) for b in right] for a in left]

    def cost(i0: int, i1: int, j0: int, j1: int) -> float:
        values = [matrix[i][j] for i in range(i0, i1) for j in range(j0, j1)]
        return sum(values) / len(values)

    return cost


def align(
    source: list[str],
    target: list[str],
    group_cost,
    max_group: int = 2,
) -> list[tuple[str, str, float]]:
    """Monotonic alignment over a group cost function; returns aligned (en, id, score) triples."""
    n, m = len(source), len(target)
    if n == 0 or m == 0:
        return []

    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            base = dp[i][j]
            if base == inf:
                continue
            for di, dj in MOVES:
                ni, nj = i + di, j + dj
                if ni > n or nj > m or di > max_group or dj > max_group:
                    continue
                cost = group_cost(i, ni, j, nj) if di and dj else GAP_COST
                if base + cost < dp[ni][nj]:
                    dp[ni][nj] = base + cost
                    back[ni][nj] = (i, j)

    if dp[n][m] == inf:
        return []

    steps: list[tuple[int, int, int, int]] = []
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]  # type: ignore[misc]
        steps.append((pi, i, pj, j))
        i, j = pi, pj
    steps.reverse()

    pairs: list[tuple[str, str, float]] = []
    for i0, i1, j0, j1 in steps:
        if i1 == i0 or j1 == j0:
            continue
        pairs.append(
            (
                " ".join(source[i0:i1]),
                " ".join(target[j0:j1]),
                1.0 - group_cost(i0, i1, j0, j1),
            )
        )
    return pairs


def keep_pair(
    source: str,
    target: str,
    min_tokens: int = 4,
    max_tokens: int = 80,
    ratio_range: tuple[float, float] = (0.5, 2.0),
) -> bool:
    n_source, n_target = len(source.split()), len(target.split())
    if n_source < min_tokens or n_target < min_tokens:
        return False
    if n_source > max_tokens or n_target > max_tokens:
        return False
    if source.strip().casefold() == target.strip().casefold():
        return False
    ratio = n_source / max(n_target, 1)
    return ratio_range[0] <= ratio <= ratio_range[1]


def build_pairs(
    papers: pd.DataFrame,
    aligner: str = "length",
    min_tokens: int = 4,
    max_tokens: int = 80,
    min_score: float = 0.0,
    max_group: int = 2,
) -> tuple[pd.DataFrame, dict]:
    cost_factory = labse_group_cost if aligner == "labse" else length_group_cost
    rows: list[dict] = []
    stats = {"papers_used": 0, "papers_skipped": 0, "dropped_qc": 0, "dropped_score": 0}

    for paper_id, source, target in papers[["paper_id", "source_en", "target_id"]].itertuples(index=False):
        if not isinstance(source, str) or not isinstance(target, str):
            stats["papers_skipped"] += 1
            continue

        source_sentences = split_english(source)
        target_sentences = split_indonesian(target)
        if not source_sentences or not target_sentences:
            stats["papers_skipped"] += 1
            continue
        if len(source_sentences) > MAX_SENTENCES or len(target_sentences) > MAX_SENTENCES:
            # abstrak yang terpecah jadi puluhan kalimat biasanya salah ekstraksi
            stats["papers_skipped"] += 1
            continue

        stats["papers_used"] += 1
        group_cost = cost_factory(source_sentences, target_sentences)
        for index, (en, id_text, score) in enumerate(
            align(source_sentences, target_sentences, group_cost, max_group)
        ):
            if score < min_score:
                stats["dropped_score"] += 1
                continue
            # shortcut: abstrak hasil terjemahan mesin belum dideteksi, tambahkan pemeriksaan similaritas saat baseline sudah stabil
            if not keep_pair(en, id_text, min_tokens, max_tokens):
                stats["dropped_qc"] += 1
                continue
            rows.append(
                {
                    "paper_id": paper_id,
                    "sent_idx": index,
                    "source_en": en,
                    "target_id": id_text,
                    "align_score": round(score, 4),
                }
            )

    columns = ["paper_id", "sent_idx", "source_en", "target_id", "align_score"]
    frame = pd.DataFrame(rows, columns=columns)
    return frame, stats


def build(
    abstracts_csv: str | Path,
    out_csv: str | Path,
    aligner: str = "length",
    min_tokens: int = 4,
    max_tokens: int = 80,
    min_score: float = 0.0,
    max_group: int = 2,
    limit: int | None = None,
) -> dict:
    papers = pd.read_csv(abstracts_csv)
    missing = REQUIRED_COLUMNS - set(papers.columns)
    if missing:
        raise ValueError(f"kolom wajib tidak ditemukan: {sorted(missing)}")

    papers = papers[papers["status"].astype(str).eq("ok")].reset_index(drop=True)
    if limit:
        papers = papers.head(limit)

    frame, stats = build_pairs(papers, aligner, min_tokens, max_tokens, min_score, max_group)
    before = len(frame)
    frame = frame.drop_duplicates(subset=["source_en", "target_id"]).reset_index(drop=True)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + ".tmp")
    frame.to_csv(temp_path, index=False, encoding="utf-8")
    temp_path.replace(out_path)

    stats.update(
        {
            "pairs": len(frame),
            "duplicates_removed": before - len(frame),
            "papers_with_pairs": int(frame["paper_id"].nunique()) if len(frame) else 0,
        }
    )
    print(" | ".join(f"{key}={value}" for key, value in stats.items()))
    print(f"written={out_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a sentence-level parallel corpus from bilingual abstracts.")
    parser.add_argument("--in", dest="source", default="data/raw/abstracts.csv", help="abstracts csv from the scraper")
    parser.add_argument("--out", dest="target", default="data/processed/parallel.csv", help="output corpus csv")
    parser.add_argument("--aligner", choices=["length", "labse"], default="length", help="length ratio or LaBSE embeddings")
    parser.add_argument("--min-tokens", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--min-score", type=float, default=0.0, help="drop pairs below this alignment score")
    parser.add_argument("--max-group", type=int, default=2, help="largest sentence group on one side (1-2 or 2-1)")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N papers")
    args = parser.parse_args()

    build(
        args.source,
        args.target,
        aligner=args.aligner,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        min_score=args.min_score,
        max_group=args.max_group,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
