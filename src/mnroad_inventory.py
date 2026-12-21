"""Write the exact headers, types and dictionary definitions of the MnROAD tables used by Stage 0B.

Appends (or replaces) one delimited section in reports/raw_header_inventory.md. Definitions are
copied from the databases' own dictionaries (MNR_DD, FWD DATA_DICTIONARY). Nothing is inferred.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnroad_extract import connect, query  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- MNROAD-COMPLETE-BEGIN -->", "<!-- MNROAD-COMPLETE-END -->"
MAIN_TABLES = ["FIELD_NOISE_OBSI_DATA_MV", "FIELD_NOISE_OBSI_SUMMARY_MV", "FIELD_TEXTURE_VAN_MV",
               "FIELD_TEXTURE_CIRCULAR_METR_MV", "SECTION_TIMELINE_MV", "SECTIONS_MV"]
FWD_TABLE = "FIELD_STIFFNESS_FWD_MV"


def md_table(df: pd.DataFrame) -> str:
    esc = lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).replace("|", "/").replace("\n", " ")  # noqa: E731
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(esc(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main() -> int:
    main_db = connect("MnROAD_2026/MnROAD_2026.accdb")
    fwd_db = connect("FIELD_STIFFNESS_FWD_MV/FIELD_STIFFNESS_FWD_MV.accdb")
    dd = query(main_db, "select * from [MNR_DD]")
    td = query(main_db, "select * from [MNR_TD]")
    fdd = query(fwd_db, "select * from [DATA_DICTIONARY]")
    parts = [BEGIN, "", "## MnROAD InfoPave complete export (2026): exact headers and dictionary definitions", "",
             "Source: `data/raw/mnroad/complete_2026/` (Access databases). Definitions are the databases' own text.", ""]
    for t in MAIN_TABLES:
        cols = [r.column_name for r in main_db.cursor().columns(table=t)]
        d = dd[dd["TABLE_NAME"] == t][["FIELD_NAME", "DATA_TYPE", "DESCRIPTION"]]
        desc = td[td["TABLE_NAME"] == t]["DESCRIPTION"].tolist()
        parts += [f"### {t}", "", f"Table description: {desc[0] if desc else '(none in MNR_TD)'}", "",
                  f"Headers ({len(cols)}): `{'`, `'.join(cols)}`", "", md_table(d), ""]
    cols = [r.column_name for r in fwd_db.cursor().columns(table=FWD_TABLE)]
    parts += [f"### {FWD_TABLE} (FWD database)", "", f"Headers ({len(cols)}): `{'`, `'.join(cols)}`", "",
              md_table(fdd), "", END, ""]
    block = "\n".join(parts)
    path = REPO / "reports" / "raw_header_inventory.md"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Raw header inventory\n\n"
    if BEGIN in text:
        text = text[: text.index(BEGIN)] + block + text[text.index(END) + len(END):].lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n\n" + block
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path} ({len(block)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
