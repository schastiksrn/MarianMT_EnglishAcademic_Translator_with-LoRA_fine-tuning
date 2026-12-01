"""Self-check for the term consistency measures. Run: python tests/test_term_consistency.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.term_consistency import build_table, score  # noqa: E402

TRAIN = pd.DataFrame(
    {
        "source_en": [
            "The CNN model classifies images.",
            "The CNN model classifies text.",
            "The CNN model is evaluated.",
            "A CNN model needs training data.",
        ],
        "target_id": [
            "Model CNN mengklasifikasikan gambar.",
            "Model CNN mengklasifikasikan teks.",
            "Model CNN dievaluasi.",
            "Model CNN membutuhkan data latih.",
        ],
    }
)


def test_acronyms_map_to_themselves():
    table = build_table(TRAIN, min_count=2, max_share=1.0)
    assert table["cnn"] == ["cnn"], table


def test_preserved_acronym_counts_as_hit():
    table = build_table(TRAIN, min_count=2, max_share=1.0)
    predictions = pd.DataFrame(
        {
            "source_en": ["The CNN model classifies images."],
            "prediction": ["Model CNN mengklasifikasikan gambar."],
        }
    )
    result = score(predictions, table, unseen_acronyms=set(), acronym_terms={"cnn"})
    assert result["acronym_seen_preservation"] == 1.0, result


def test_dropped_acronym_counts_as_miss():
    table = build_table(TRAIN, min_count=2, max_share=1.0)
    predictions = pd.DataFrame(
        {
            "source_en": ["The CNN model classifies images."],
            "prediction": ["Model jaringan saraf mengklasifikasikan gambar."],
        }
    )
    result = score(predictions, table, unseen_acronyms=set(), acronym_terms={"cnn"})
    assert result["acronym_seen_preservation"] == 0.0, result


def test_unseen_acronyms_are_tracked_separately():
    table = build_table(TRAIN, min_count=2, max_share=1.0)
    predictions = pd.DataFrame(
        {
            "source_en": ["We compare with VADER sentiment."],
            "prediction": ["Kami membandingkan dengan VADER sentimen."],
        }
    )
    result = score(predictions, table, unseen_acronyms={"VADER"}, acronym_terms={"cnn"})
    assert result["unseen_acronym_preservation"] == 1.0, result
    assert result["unseen_occurrences"] == 1, result


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"pass {name}")
    print("all checks passed")
