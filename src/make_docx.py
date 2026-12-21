"""Build manuscript/main.docx from manuscript/main.tex (no content is changed, only the file format).

Needs a compiled manuscript (manuscript/main.pdf and main.aux), PyMuPDF, python-docx and pypandoc_binary.
Steps: inline the \\input tables, resolve \\ref from main.aux, number the captions, swap the TikZ schematic for a
render of the compiled PDF, point figures at their PNG files, run pandoc with the bibliography, then restyle tables.
Run: py src/make_docx.py
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import fitz
import pypandoc
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

REPO = Path(__file__).resolve().parents[1]
MS = REPO / "manuscript"
BUILD = MS / "docx_build"


def aux_numbers() -> dict:
    return dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", (MS / "main.aux").read_text(encoding="utf-8")))


def render_schematic(out: Path) -> None:
    """Crop the vector schematic (Figure 1) out of the compiled PDF at 300 dpi."""
    doc = fitz.open(MS / "main.pdf")
    for page in doc:
        cap = [b for b in page.get_text("blocks") if b[4].strip().startswith("Figure 1:")]
        if not cap:
            continue
        y_cap = cap[0][1]
        rects = [d["rect"] for d in page.get_drawings() if d["rect"].y1 < y_cap and d["rect"].width > 2]
        box = rects[0]
        for r in rects[1:]:
            box |= r
        for b in page.get_text("blocks"):
            if b[3] < y_cap and b[1] >= box.y0 - 4:
                box |= fitz.Rect(b[:4])
        box = fitz.Rect(box.x0 - 6, box.y0 - 6, box.x1 + 6, min(box.y1 + 6, y_cap - 2)) & page.rect
        page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72), clip=box).save(out)
        return
    raise RuntimeError("Figure 1 caption not found in main.pdf")


def preprocess(tex: str, nums: dict) -> str:
    def inline(m):
        body = (MS / (m.group(1) + ".tex")).read_text(encoding="utf-8")
        body = body.replace("\\resizebox{\\linewidth}{!}{%\n", "").replace("\\end{tabular}}", "\\end{tabular}")
        return body
    tex = re.sub(r"\\input\{(tables/[^}]+)\}", inline, tex)
    tex = re.sub(r"\\input\{(generated/numbers)\}", lambda m: (MS / "generated" / "numbers.tex").read_text(encoding="utf-8"), tex)

    # TikZ schematic -> rendered image
    m = re.search(r"\\begin\{figure\*?\}.*?\\begin\{tikzpicture\}.*?\\end\{figure\*?\}", tex, re.S)
    assert m, "schematic figure not found"
    cap = re.search(r"\\caption\{(.*?)\}\s*\\label\{([^}]+)\}", m.group(0), re.S)
    new = ("\\begin{figure}\n\\includegraphics{docx_build/fig1_schematic.png}\n\\caption{" + cap.group(1) + "}\n\\label{" + cap.group(2) + "}\n\\end{figure}")
    tex = tex.replace(m.group(0), new)

    # number the captions, then resolve references
    def caption(m):
        label = m.group(2)
        kind = "Table" if label.startswith("tab:") else "Figure"
        return "\\caption{" + f"{kind} {nums[label]}. " + m.group(1) + "}\n\\label{" + label + "}"
    tex = re.sub(r"\\caption\{(.*?)\}\s*\\label\{([^}]+)\}", caption, tex, flags=re.S)
    tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: nums[m.group(1)], tex)

    tex = re.sub(r"(\\includegraphics\[[^\]]*\]\{)\.\./figures/([^}]+)\.pdf\}", r"\1../figures/\2.png}", tex)
    for junk in ("\\FloatBarrier", "\\allowbreak", "\\onehalfspacing", "\\centering"):
        tex = tex.replace(junk, "")
    tex = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", lambda m: "\\section*{References}\n", tex)
    tex = tex.replace("\\begin{table}[H]", "\\begin{table}").replace("\\begin{figure}[H]", "\\begin{figure}")
    return tex


def set_borders(table, top=True, bottom=True, header=True) -> None:
    tbl = table._tbl
    props = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, on in (("top", top), ("bottom", bottom)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if on else "nil")
        el.set(qn("w:sz"), "8")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    props.append(borders)
    if header and table.rows:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            b = OxmlElement("w:tcBorders")
            el = OxmlElement("w:bottom")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), "000000")
            b.append(el)
            tcPr.append(b)


def restyle(path: Path) -> None:
    doc = Document(path)
    for st in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if st in [s.name for s in doc.styles]:
            f = doc.styles[st].font
            f.name = "Times New Roman"
            f.size = Pt(11)
    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_borders(table)
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(0)
                    for r in p.runs:
                        r.font.size = Pt(8.5)
                        r.font.name = "Times New Roman"
    for p in doc.paragraphs:
        if p.text.startswith(("Table ", "Figure ")) and p.style.name == "Image Caption":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.save(path)


def main() -> int:
    BUILD.mkdir(exist_ok=True)
    try:
        render_schematic(BUILD / "fig1_schematic.png")
        tex = preprocess((MS / "main.tex").read_text(encoding="utf-8"), aux_numbers())
        src = MS / "docx_build" / "main_docx.tex"
        src.write_text(tex, encoding="utf-8")
        csl = BUILD / "ieee.csl"
        if not csl.exists():
            try:
                import urllib.request
                urllib.request.urlretrieve("https://raw.githubusercontent.com/citation-style-language/styles/master/ieee.csl", csl)
            except Exception as exc:  # falls back to pandoc's default author-date style
                print("IEEE style not downloaded:", exc)
        extra = ["--citeproc", "--bibliography=references.bib", "--number-sections", "--resource-path=.:docx_build"]
        if csl.exists():
            extra.append(f"--csl={csl.relative_to(MS).as_posix()}")
        out = MS / "main.docx"
        import os
        os.chdir(MS)
        pypandoc.convert_file(str(src.relative_to(MS)), "docx", format="latex", outputfile=str(out), extra_args=extra)
        restyle(out)
        print("written", out)
    finally:
        if "--keep" not in sys.argv:
            shutil.rmtree(BUILD, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
