"""Self-check for the alignment and filtering in build_corpus. Run: python tests/test_build_corpus.py"""

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import build_corpus as bc  # noqa: E402


def test_normalize_collapses_whitespace():
    assert bc.normalize("  a\u00ad b  \n c ") == "a b c"


def test_align_keeps_every_sentence_in_order():
    source = [
        "This paper proposes a method for text classification.",
        "The evaluation uses two Indonesian datasets.",
        "Results show a small but consistent gain.",
    ]
    target = [
        "Makalah ini mengusulkan metode untuk klasifikasi teks.",
        "Evaluasi menggunakan dua kumpulan data bahasa Indonesia.",
        "Hasil menunjukkan kenaikan kecil namun konsisten.",
    ]
    pairs = bc.align(source, target, bc.length_group_cost(source, target))

    assert len(pairs) == 3, pairs
    assert " ".join(pair[0] for pair in pairs) == " ".join(source)
    assert " ".join(pair[1] for pair in pairs) == " ".join(target)


def test_align_handles_unbalanced_sentence_counts():
    source = ["A very short introduction.", "A considerably longer closing sentence about results."]
    target = ["Pendahuluan singkat.", "Kalimat penutup yang jauh lebih panjang.", "Tentang hasil penelitian."]
    pairs = bc.align(source, target, bc.length_group_cost(source, target))

    assert pairs, pairs
    assert all(pair[0].strip() and pair[1].strip() for pair in pairs)
    assert " ".join(pair[0] for pair in pairs) == " ".join(source)
    assert " ".join(pair[1] for pair in pairs) == " ".join(target)


def test_align_empty_side_returns_nothing():
    assert bc.align([], ["Satu kalimat."], []) == []


def test_keep_pair_rejects_short_long_and_skewed():
    assert not bc.keep_pair("too short", "juga pendek")
    assert bc.keep_pair("This sentence has enough tokens to pass.", "Kalimat ini punya token cukup untuk lolos.")
    assert not bc.keep_pair(" ".join(["kata"] * 90), " ".join(["kata"] * 90))
    assert not bc.keep_pair(" ".join(["kata"] * 30), " ".join(["kata"] * 5))


def test_keep_pair_rejects_identical_sides():
    assert not bc.keep_pair("Midi Utama Indonesia Tbk.", "Midi Utama Indonesia Tbk.")
    assert not bc.keep_pair("Midi Utama Indonesia Tbk.", "midi utama indonesia tbk.")


def test_build_writes_atomic_csv_without_duplicates():
    original_en, original_id = bc.split_english, bc.split_indonesian
    bc.split_english = lambda text: [part.strip() for part in text.split("|") if part.strip()]
    bc.split_indonesian = bc.split_english
    try:
        with tempfile.TemporaryDirectory() as tmp:
            source_csv = Path(tmp) / "abstracts.csv"
            out_csv = Path(tmp) / "parallel.csv"
            pd.DataFrame(
                [
                    {
                        "paper_id": "1",
                        "status": "ok",
                        "source_en": "First english sentence here.|Second english sentence here.",
                        "target_id": "Kalimat pertama di sini.|Kalimat kedua di sini.",
                    },
                    {
                        "paper_id": "2",
                        "status": "ok",
                        "source_en": "First english sentence here.|Second english sentence here.",
                        "target_id": "Kalimat pertama di sini.|Kalimat kedua di sini.",
                    },
                    {
                        "paper_id": "3",
                        "status": "gagal",
                        "source_en": "Should be ignored entirely.",
                        "target_id": "Harus diabaikan seluruhnya.",
                    },
                ]
            ).to_csv(source_csv, index=False, encoding="utf-8")

            stats = bc.build(source_csv, out_csv)
            rows = pd.read_csv(out_csv)

            assert stats["papers_used"] == 2, stats
            assert len(rows) == 2, rows
            assert set(rows["paper_id"]) == {1}, rows
            assert rows.duplicated(subset=["source_en", "target_id"]).sum() == 0
            assert not out_csv.with_name(out_csv.name + ".tmp").exists()
    finally:
        bc.split_english, bc.split_indonesian = original_en, original_id


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"pass {name}")
    print("all checks passed")
