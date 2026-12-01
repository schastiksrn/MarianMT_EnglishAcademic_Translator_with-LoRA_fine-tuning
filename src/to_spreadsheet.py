"""Convert a result csv into a readable Excel sheet.

Usage:
    python -m src.to_spreadsheet --in results/baseline_marian/predictions.csv \
        --out results/baseline_marian/predictions.xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="DDEBF7")
TEXT_COLUMNS = ("source_en", "target_id", "prediction", "teks_inggris", "terjemahan_model")


def column_width(series: pd.Series, name: str) -> int:
    if name in TEXT_COLUMNS:
        return 72
    longest = int(series.astype(str).str.len().max() or 0)
    return max(12, min(40, longest + 2))


def to_sheet(csv_path: str | Path, out_xlsx: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if {"source_en", "prediction"} <= set(frame.columns):
        # hasil model diletakkan tepat di samping teks sumber agar mudah dibandingkan
        order = [name for name in frame.columns if name != "prediction"]
        order.insert(order.index("source_en") + 1, "prediction")
        frame = frame[order]
    if "no" not in frame.columns:
        frame.insert(0, "no", range(1, len(frame) + 1))

    out_path = Path(out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="data")
        sheet = writer.sheets["data"]

        for index, name in enumerate(frame.columns, start=1):
            sheet.column_dimensions[get_column_letter(index)].width = column_width(frame[name], name)
            header = sheet.cell(row=1, column=index)
            header.font = Font(bold=True)
            header.fill = HEADER_FILL
            header.alignment = Alignment(vertical="center")

        for row in sheet.iter_rows(min_row=2, max_row=len(frame) + 1):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")

        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions

    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a result csv into a formatted Excel sheet.")
    parser.add_argument("--in", dest="source", required=True, help="input csv")
    parser.add_argument("--out", dest="target", required=True, help="output xlsx")
    args = parser.parse_args()

    frame = to_sheet(args.source, args.target)
    print(f"rows={len(frame)} | columns={len(frame.columns)} | written={args.target}")


if __name__ == "__main__":
    main()
