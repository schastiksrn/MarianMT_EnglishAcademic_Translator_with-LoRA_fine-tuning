"""Self-check for the paired bootstrap. Run: python tests/test_significance.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.significance import bootstrap  # noqa: E402

REFERENCES = [
    "Hasil penelitian menunjukkan peningkatan akurasi.",
    "Metode ini menggunakan jaringan saraf konvolusi.",
    "Data diambil dari dua puluh jurnal.",
    "Sistem diuji dengan pengguna akhir.",
]


def test_identical_systems_show_no_gap():
    same = list(REFERENCES)
    result = bootstrap(same, same, REFERENCES, n_boot=50)
    assert result["bleu"]["delta"] == 0.0, result
    assert result["bleu"]["p_system_not_better"] == 1.0, result


def test_better_system_has_positive_delta():
    better = list(REFERENCES)
    worse = [text.lower() for text in REFERENCES]
    result = bootstrap(worse, better, REFERENCES, n_boot=50)
    assert result["bleu"]["delta"] > 0, result
    assert result["bleu"]["p_system_not_better"] == 0.0, result


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"pass {name}")
    print("all checks passed")
