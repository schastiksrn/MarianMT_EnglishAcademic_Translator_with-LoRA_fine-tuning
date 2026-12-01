"""Build a blind A/B scoring sheet from two systems' predictions.

Each row shows the same source sentence with two translations labelled A and B,
whose order is randomised per row. The mapping is written to a separate key file
that must not be shared with the raters.

Usage:
    python -m src.make_human_eval --baseline results/baseline_marian/predictions.csv \
        --system results/lora/predictions.csv --n 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

INSTRUCTIONS = [
    ("Cara mengisi", ""),
    ("", ""),
    ("1. Isi nama penilai di kolom penilai.", ""),
    ("2. Baca teks Inggris, lalu baca terjemahan A dan terjemahan B.", ""),
    ("3. Beri nilai kecukupan 1-5: seberapa lengkap makna teks Inggris tersampaikan.", ""),
    ("4. Beri nilai kelancaran 1-5: seberapa wajar bahasa Indonesianya, tanpa melihat teks Inggris.", ""),
    ("5. Kedua terjemahan berasal dari dua sistem berbeda, tetapi tidak diketahui mana yang mana.", ""),
    ("6. Isi catatan hanya kalau ada kesalahan istilah yang mencolok.", ""),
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


def make_sheet(
    baseline_csv: str | Path,
    system_csv: str | Path,
    out_xlsx: str | Path,
    key_csv: str | Path,
    n: int = 50,
    seed: int = 13,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = pd.read_csv(baseline_csv)
    system = pd.read_csv(system_csv)
    if len(baseline) != len(system):
        raise ValueError(f"jumlah baris berbeda: {len(baseline)} vs {len(system)}")
    if not baseline["source_en"].equals(system["source_en"]):
        raise ValueError("urutan kalimat sumber berbeda; kedua file harus dievaluasi pada test set yang sama")

    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(len(baseline), size=min(n, len(baseline)), replace=False))

    rows = []
    key = []
    for number, index in enumerate(picked, start=1):
        base_text = baseline["prediction"].iloc[index]
        system_text = system["prediction"].iloc[index]
        system_is_a = bool(rng.random() < 0.5)
        rows.append(
            {
                "no": number,
                "penilai": "",
                "teks_inggris": baseline["source_en"].iloc[index],
                "terjemahan_A": system_text if system_is_a else base_text,
                "terjemahan_B": base_text if system_is_a else system_text,
                "kecukupan_A": "",
                "kelancaran_A": "",
                "kecukupan_B": "",
                "kelancaran_B": "",
                "catatan": "",
            }
        )
        key.append(
            {
                "no": number,
                "paper_id": baseline["paper_id"].iloc[index],
                "sent_idx": baseline["sent_idx"].iloc[index],
                "A": "lora" if system_is_a else "baseline",
                "B": "baseline" if system_is_a else "lora",
            }
        )

    sheet = pd.DataFrame(rows)
    mapping = pd.DataFrame(key)

    out_path = Path(out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        pd.DataFrame(INSTRUCTIONS, columns=["petunjuk", "keterangan"]).to_excel(
            writer, sheet_name="petunjuk", index=False
        )
        sheet.to_excel(writer, sheet_name="penilaian", index=False)

        worksheet = writer.sheets["penilaian"]
        widths = {"A": 6, "B": 16, "C": 52, "D": 52, "E": 14, "F": 15, "G": 14, "H": 15, "I": 30}
        for column, width in widths.items():
            worksheet.column_dimensions[column].width = width
        worksheet.freeze_panes = "A2"
        for row in worksheet.iter_rows(min_row=2, max_row=len(sheet) + 1):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for column in ("E", "F", "G", "H"):
            for cell in worksheet[column][1:]:
                cell.fill = PatternFill("solid", fgColor="FFF2CC")

        scale = DataValidation(type="whole", operator="between", formula1=1, formula2=5, allow_blank=True)
        scale.error = "nilai 1 sampai 5"
        worksheet.add_data_validation(scale)
        scale.add(f"E2:H{len(sheet) + 1}")

        guide = writer.sheets["petunjuk"]
        guide.column_dimensions["A"].width = 32
        guide.column_dimensions["B"].width = 70
        for cell in guide["A"]:
            if cell.row in (1, 10, 17):
                cell.font = Font(bold=True)

    key_path = Path(key_csv)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(key_path, index=False, encoding="utf-8")
    return sheet, mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a blind A/B scoring sheet from two prediction files.")
    parser.add_argument("--baseline", default="results/baseline_marian/predictions.csv")
    parser.add_argument("--system", default="results/lora/predictions.csv")
    parser.add_argument("--out", default="results/human_eval/penilaian_ab.xlsx")
    parser.add_argument("--key", default="results/human_eval/kunci_ab.csv", help="answer key, do not share")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    sheet, mapping = make_sheet(args.baseline, args.system, args.out, args.key, args.n, args.seed)
    balance = mapping["A"].value_counts().to_dict()
    print(f"sampled={len(sheet)} | A={balance} | sheet={args.out} | key={args.key}")


if __name__ == "__main__":
    main()
