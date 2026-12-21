"""Deterministic extraction of every table found in the report PDFs under data/raw/.

Rules: cells are written verbatim as strings (no numeric conversion, no cleaning
beyond trimming surrounding whitespace, no row filling or interpolation). Each
table becomes one CSV named p<page>_t<index>.csv, and an index CSV records the
source file, page, shape and first row so that nothing is silently dropped.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pdfplumber

SOURCES = {
    "mnroad_capt": "data/raw/mnroad/dot_30797_DS1.pdf",
    "caltrans_ucprc": "data/raw/caltrans/f0016644-2008-02-task-1200a-5of5-pavement.pdf",
    "ncat_phase6": "data/raw/ncat/dot_61927_DS1.pdf",
}


def extract(root: Path) -> list[dict]:
    index: list[dict] = []
    for key, rel in SOURCES.items():
        pdf_path = root / rel
        out_dir = root / "data" / "interim" / key
        out_dir.mkdir(parents=True, exist_ok=True)
        with pdfplumber.open(pdf_path) as pdf:
            for page_no, page in enumerate(pdf.pages, start=1):
                try:
                    tables = page.extract_tables()
                except Exception as exc:  # corrupt page: record, do not guess
                    index.append({"source": key, "page": page_no, "table": -1, "rows": 0,
                                  "cols": 0, "first_row": f"EXTRACTION_ERROR {type(exc).__name__}"})
                    continue
                for t_idx, table in enumerate(tables, start=1):
                    rows = [[(c or "").strip() for c in row] for row in table if row]
                    if not rows:
                        continue
                    name = f"p{page_no:04d}_t{t_idx}.csv"
                    with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
                        csv.writer(fh).writerows(rows)
                    index.append({"source": key, "page": page_no, "table": t_idx,
                                  "rows": len(rows), "cols": max(len(r) for r in rows),
                                  "first_row": " | ".join(rows[0])[:160].replace("\n", " ")})
    return index


def main(root: Path) -> None:
    index = extract(root)
    out = root / "data" / "interim" / "pdf_table_index.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "page", "table", "rows", "cols", "first_row"])
        w.writeheader()
        w.writerows(index)
    by = {}
    for r in index:
        by[r["source"]] = by.get(r["source"], 0) + 1
    print("tables per source:", by)
    print("index:", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
