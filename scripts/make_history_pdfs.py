"""Write the synthetic longitudinal reports as PDFs, for uploading through the API.

python -m scripts.make_history_pdfs     # -> data/synthetic_reports/histories/*.pdf
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from app.synthetic.histories import PATIENTS, report_lines

OUT = Path("data/synthetic_reports/histories")
COLUMN_X = (50, 230, 330, 440)


def write_pdf(lines: list[str], path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 60.0
    for line in lines:
        cells = line.split("  ")
        if len(cells) == 4:  # table row: one cell per column
            for x, cell in zip(COLUMN_X, cells, strict=True):
                page.insert_text((x, y), cell, fontsize=11, fontname="helv")
        else:
            page.insert_text((50, y), line.replace("µ", "u"), fontsize=11, fontname="helv")
        y += 22
    doc.save(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    count = 0
    for patient in PATIENTS:
        for i, visit in enumerate(patient.visits, start=1):
            write_pdf(report_lines(patient, visit), OUT / f"{patient.patient_id}_{i:02d}.pdf")
            count += 1
    print(f"Wrote {count} synthetic PDFs to {OUT}")


if __name__ == "__main__":
    main()
