"""Self-check for the paper-level split. Run: python tests/test_split_data.py"""

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import split_data  # noqa: E402


def make_frame(n_papers: int = 100, rows_per_paper: int = 4) -> pd.DataFrame:
    rows = []
    for paper in range(n_papers):
        for index in range(rows_per_paper):
            rows.append(
                {
                    "paper_id": paper,
                    "sent_idx": index,
                    "source_en": f"english sentence {paper} {index}",
                    "target_id": f"kalimat indonesia {paper} {index}",
                    "align_score": 0.9,
                }
            )
    return pd.DataFrame(rows)


def test_no_paper_appears_in_two_splits():
    splits = split_data.split_by_paper(make_frame())
    sets = {name: set(part["paper_id"]) for name, part in splits.items()}
    assert not sets["train"] & sets["valid"]
    assert not sets["train"] & sets["test"]
    assert not sets["valid"] & sets["test"]


def test_every_row_is_assigned():
    frame = make_frame()
    splits = split_data.split_by_paper(frame)
    assert sum(len(part) for part in splits.values()) == len(frame)


def test_ratios_are_close_to_target():
    splits = split_data.split_by_paper(make_frame(200))
    assert len(splits["test"]) == 20 * 4, len(splits["test"])
    assert len(splits["valid"]) == 20 * 4, len(splits["valid"])
    assert len(splits["train"]) == 160 * 4, len(splits["train"])


def test_same_seed_gives_same_split():
    first = split_data.split_by_paper(make_frame(), seed=7)["test"]["paper_id"].tolist()
    second = split_data.split_by_paper(make_frame(), seed=7)["test"]["paper_id"].tolist()
    assert first == second


def test_write_splits_creates_three_files():
    with tempfile.TemporaryDirectory() as tmp:
        split_data.write_splits(split_data.split_by_paper(make_frame()), tmp)
        for name in ("train", "valid", "test"):
            assert (Path(tmp) / f"{name}.csv").exists()
            assert not (Path(tmp) / f"{name}.csv.tmp").exists()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"pass {name}")
    print("all checks passed")
