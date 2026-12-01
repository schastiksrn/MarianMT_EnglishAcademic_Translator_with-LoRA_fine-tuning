"""Self-check for the parts of train.py that do not need a GPU. Run: python tests/test_train.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train import IGNORE_INDEX, decode  # noqa: E402


class FakeTokenizer:
    pad_token_id = 0

    def batch_decode(self, rows, skip_special_tokens=True):
        return [" ".join(str(int(token)) for token in row if int(token) != 0) for row in rows]


def test_decode_drops_masked_labels():
    assert decode([[5, 6, IGNORE_INDEX, IGNORE_INDEX]], FakeTokenizer()) == ["5 6"]


def test_decode_keeps_predictions_without_mask():
    assert decode([[7, 8, 9]], FakeTokenizer()) == ["7 8 9"]


def test_decode_handles_empty_rows():
    assert decode([[]], FakeTokenizer()) == [""]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"pass {name}")
    print("all checks passed")
