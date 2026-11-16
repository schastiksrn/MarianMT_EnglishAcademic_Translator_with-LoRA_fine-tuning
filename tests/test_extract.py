"""Self-check for the risky parts of scrape_sinta. Run: python tests/test_extract.py"""

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scrape_sinta import (  # noqa: E402
    ABSTRAK_MARK,
    ABSTRACT_MARK,
    BING_END,
    BINDO_END,
    clean_text,
    load_cache,
    pick_abstract,
    write_outputs,
)

SAMPLE = clean_text(
    "Penerapan Model Pembelajaran Mesin untuk Klasifikasi Teks "
    "Abstrak Penelitian ini bertujuan menguji model pembelajaran mesin pada data teks "
    "berbahasa Indonesia. Kata kunci: pembelajaran mesin, klasifikasi "
    "Abstract This study evaluates a machine learning model on Indonesian text data. "
    "Keywords: machine learning, classification"
)


def test_pick_abstract():
    bindo, _ = pick_abstract(SAMPLE, ABSTRAK_MARK, BINDO_END, True)
    bing, _ = pick_abstract(SAMPLE, ABSTRACT_MARK, BING_END, False)

    assert bindo.startswith("Penelitian ini"), bindo[:60]
    assert "Kata kunci" not in bindo, bindo
    assert bing.startswith("This study"), bing[:60]
    assert "Keywords" not in bing, bing


def test_load_cache_skips_truncated_line():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "articles.jsonl"
        path.write_text(
            '{"article_id": "1", "status": "ok"}\n{"article_id": "2", "sta',
            encoding="utf-8",
        )
        done = load_cache(path)
        assert list(done) == ["1"], done


def test_write_outputs_keeps_every_record():
    records = [
        {
            "article_id": str(i),
            "judul": f"Judul {i}",
            "tahun": "2024",
            "doi": "",
            "url": "",
            "status": "ok",
            "bing": "English abstract",
            "bindo": "Abstrak Indonesia",
            "catatan": "",
        }
        for i in (1, 2, 3)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        write_outputs(records, Path(tmp))
        rows = list(csv.DictReader(open(Path(tmp) / "abstracts.csv", encoding="utf-8")))
        assert len(rows) == 3, rows
        assert not (Path(tmp) / "abstracts.csv.tmp").exists()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"pass {name}")
    print("all checks passed")
