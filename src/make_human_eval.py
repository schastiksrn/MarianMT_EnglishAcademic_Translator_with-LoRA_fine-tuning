"""Turn model predictions into a scoring sheet for human evaluation.

Usage:
    python -m src.make_human_eval --pred results/baseline_marian/predictions.csv \
        --out results/human_eval/penilaian_baseline.xlsx --n 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

INSTRUCTIONS = [
    ("Cara mengisi", ""),
    ("", ""),
    ("1. Isi nama penilai di kolom penilai.", ""),
    ("2. Baca teks Inggris, lalu baca terjemahannya.", ""),
    ("3. Beri nilai kecukupan 1-5: seberapa lengkap makna teks Inggris tersampaikan.", ""),
    ("4. Beri nilai kelancaran 1-5: seberapa wajar bahasa Indonesianya, tanpa melihat teks Inggris.", ""),
    ("5. Isi catatan hanya kalau ada kesalahan istilah yang mencolok.", ""),
    ("", ""),
    ("Skala kecukupan", ""),
    ("5", "seluruh makna tersampaikan, tidak ada yang hilang atau bertambah"),
    ("4", "hampir semua makna tersampaikan, detail kecil hilang"),
    ("3", "inti kalimat tersampaikan, sebagian makna hilang atau menyimpang"),
    ("2", "banyak makna hilang sehingga sulit dipahami"),
    ("1", "salah total atau tidak berkaitan dengan teks sumber"),
    ("", ""),
    ("Skala kelancaran", ""),
    ("5", "seperti tulisan manusia, tata bahasa dan pilihan kata tepat"),
    ("4", "lancar, ada sedikit kekakuan"),
    ("3", "dapat dipahami, ada kesalahan tata bahasa"),
    ("2", "sulit dibaca, banyak kesalahan"),
    ("1", "tidak dapat dipahami"),
]


def make_sheet(predictions_csv: str | Path, out_xlsx: str | Path, n: int, seed: int) -> pd.DataFrame:
    frame = pd.read_csv(predictions_csv)
    missing = {"source_en", "prediction"} - set(frame.columns)
    if missing:
        raise ValueError(f"kolom wajib tidak ditemukan: {sorted(missing)}")

    sample = frame.sample(n=min(n, len(frame)), random_state=seed).reset_index(drop=True)
    sheet = pd.DataFrame(
        {
            "no": range(1, len(sample) + 1),
            "penilai": "",
            "teks_inggris": sample["source_en"],
            "terjemahan_model": sample["prediction"],
            "kecukupan_1_5": "",
            "kelancaran_1_5": "",
            "catatan": "",
        }
    )

    out_path = Path(out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        pd.DataFrame(INSTRUCTIONS, columns=["petunjuk", "keterangan"]).to_excel(
            writer, sheet_name="petunjuk", index=False
        )
        sheet.to_excel(writer, sheet_name="penilaian", index=False)

        worksheet = writer.sheets["penilaian"]
        widths = {"A": 6, "B": 16, "C": 60, "D": 60, "E": 14, "F": 15, "G": 30}
        for column, width in widths.items():
            worksheet.column_dimensions[column].width = width
        worksheet.freeze_panes = "A2"
        for row in worksheet.iter_rows(min_row=2, max_row=len(sheet) + 1):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for column in ("E", "F"):
            for cell in worksheet[column][1:]:
                cell.fill = PatternFill("solid", fgColor="FFF2CC")

        scale = DataValidation(type="whole", operator="between", formula1=1, formula2=5, allow_blank=True)
        scale.error = "nilai 1 sampai 5"
        worksheet.add_data_validation(scale)
        scale.add(f"E2:F{len(sheet) + 1}")

        guide = writer.sheets["petunjuk"]
        guide.column_dimensions["A"].width = 32
        guide.column_dimensions["B"].width = 70
        for cell in guide["A"]:
            if cell.row in (1, 9, 16):
                cell.font = Font(bold=True)

    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an Excel scoring sheet from model predictions.")
    parser.add_argument("--pred", default="results/baseline_marian/predictions.csv", help="predictions csv")
    parser.add_argument("--out", default="results/human_eval/penilaian_baseline.xlsx", help="output xlsx")
    parser.add_argument("--n", type=int, default=50, help="how many sentences to sample")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    sheet = make_sheet(args.pred, args.out, args.n, args.seed)
    print(f"sampled={len(sheet)} | written={args.out}")


if __name__ == "__main__":
    main()
