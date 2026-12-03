"""
FAQ content for the dashboard.

The in-app ❓ FAQ page is a dedicated dashboard FAQ:
    data/faq/dashboard_faq.json

The project charter (data/faq/Project_Charter.docx, with faq.json as a dump of it)
is kept on disk but is not used as the live FAQ, so coursework text and unanswered
placeholders do not appear in the app. To refresh the charter dump only:

    python -m src.faq_loader --charter
"""
import argparse
import json
from pathlib import Path

FAQ_DIR = Path(__file__).resolve().parent.parent / "data" / "faq"
DASHBOARD_FAQ_PATH = FAQ_DIR / "dashboard_faq.json"
DOCX_PATH = FAQ_DIR / "Project_Charter.docx"
JSON_PATH = FAQ_DIR / "faq.json"
DOC_TITLE = "DATA101M - Project Charter"

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _run_bold(r) -> bool:
    rpr = r.find(_W + "rPr")
    if rpr is None:
        return False
    b = rpr.find(_W + "b")
    return b is not None and b.get(_W + "val") not in ("0", "false")


def _run_text(r) -> str:
    out = []
    for c in r:
        if c.tag == _W + "t":
            out.append(c.text or "")
        elif c.tag == _W + "tab":
            out.append("\t")
        elif c.tag in (_W + "br", _W + "cr"):
            out.append("\n")
    return "".join(out)


def _paragraph_segments(p_el) -> list:
    """[[text, bold], ...] for one paragraph, including text inside hyperlinks."""
    segs = []
    for child in p_el:
        runs = [child] if child.tag == _W + "r" else (child.findall(_W + "r") if child.tag == _W + "hyperlink" else [])
        for r in runs:
            t = _run_text(r)
            if not t:
                continue
            b = _run_bold(r)
            if segs and segs[-1][1] == b:
                segs[-1][0] += t
            else:
                segs.append([t, b])
    return segs


def _cell_paragraphs(cell) -> list:
    return [_paragraph_segments(p._p) for p in cell.paragraphs]


def parse_docx(path: Path = DOCX_PATH) -> dict:
    from docx import Document  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    blocks = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.split("}")[-1]
        if tag == "p":
            p = Paragraph(el, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            runs = [r for r in p.runs if r.text.strip()]
            all_bold = bool(runs) and all(r.bold for r in runs)
            big = any(r.font.size is not None and r.font.size.pt >= 12 for r in runs)
            if style.startswith("heading 1") or style == "title":
                blocks.append({"type": "title", "text": text})
            elif style.startswith("heading") or (all_bold and big):
                blocks.append({"type": "section", "text": text})
            else:
                blocks.append({"type": "note", "text": text})
        elif tag == "tbl":
            t = Table(el, doc)
            rows = []
            for row in t.rows:
                cells = row.cells
                if not cells:
                    continue
                q = cells[0].text.strip()
                a = _cell_paragraphs(cells[1]) if len(cells) > 1 else []
                while a and not "".join(s[0] for s in a[-1]).strip():
                    a.pop()
                rows.append({"q": q, "a": a})
            if rows:
                blocks.append({"type": "table", "rows": rows})
    return {"title": DOC_TITLE, "source": path.name, "blocks": blocks}


def load_faq() -> dict:
    """Live FAQ from dashboard_faq.json. Falls back to the charter only if that file is missing."""
    if DASHBOARD_FAQ_PATH.is_file():
        data = json.loads(DASHBOARD_FAQ_PATH.read_text(encoding="utf-8"))
        data["loaded_from"] = "dashboard_faq.json"
        data.setdefault("source", "Dashboard FAQ (v3)")
        return data
    try:
        data = parse_docx()
        data["loaded_from"] = "docx (dashboard_faq.json missing)"
        return data
    except Exception as exc:
        try:
            data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
            data["loaded_from"] = f"faq.json (dashboard FAQ missing; docx: {type(exc).__name__})"
            return data
        except Exception:
            return {"title": "Dashboard FAQ", "source": "", "blocks": [], "loaded_from": "none"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAQ helper for the dashboard.")
    parser.add_argument("--charter", action="store_true",
                        help="Re-extract Project_Charter.docx into data/faq/faq.json (does not change the live FAQ).")
    args = parser.parse_args()
    if args.charter:
        data = parse_docx()
        JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        n = sum(len(b["rows"]) for b in data["blocks"] if b["type"] == "table")
        print(f"Wrote {JSON_PATH} ({len(data['blocks'])} blocks, {n} question rows). Live FAQ is still {DASHBOARD_FAQ_PATH.name}.")
    else:
        data = load_faq()
        n = sum(len(b["rows"]) for b in data.get("blocks", []) if b.get("type") == "table")
        print(f"Live FAQ: {data.get('source')} (loaded_from={data.get('loaded_from')}, {n} questions)")
