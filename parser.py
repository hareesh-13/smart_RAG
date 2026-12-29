"""Page-local text windows, ruled tables and caption blocks."""
import re
from contextlib import closing
from itertools import groupby

import pdfplumber
import pymupdf

CAPTION = re.compile(r"^(?:Figure|Fig\.)\s*\d+(?:\.\d+)*\b", re.I)
MAX_ITEMS = 2000
MAX_CHARS = 2_000_000


def markdown_row(cells):
    def escape(value):
        return " ".join((value or "").split()).replace("\\", "\\\\").replace("|", "\\|")
    return "| " + " | ".join(map(escape, cells)) + " |"


def page_items(page, layout):
    tables = layout.find_tables()
    for number, table in enumerate(tables, 1):
        rows = table.extract()
        if len(rows) < 2:
            continue
        header = markdown_row(rows[0]) + "\n" + markdown_row(["---"] * len(rows[0]))
        for row_id, row in enumerate(rows[1:], 1):
            if any(row):
                yield "table", f"Table {number} row {row_id}", header + "\n" + markdown_row(row)

    boxes = [pymupdf.Rect(t.bbox) for t in tables if len(t.rows) >= 2]
    rotation = page.rotation_matrix
    prose = []
    # Preserve block and line boundaries without loading embedded image data.
    for _, block in groupby(page.get_text("words"), key=lambda w: w[5]):
        caption = []
        label = ""
        for _, line in groupby(block, key=lambda w: w[6]):
            words = []
            for x0, y0, x1, y1, word, *_ in line:
                center = pymupdf.Point((x0+x1)/2, (y0+y1)/2) * rotation
                if not any(center in box for box in boxes):
                    words.append(word)
            content = " ".join(words)
            match = CAPTION.match(content)
            if match:
                if caption:
                    yield "figure", label, " ".join(caption)
                label = match.group()
                caption = [content]
            elif caption:
                caption.append(content)
            else:
                prose.extend(words)
        if caption:
            yield "figure", label, " ".join(caption)

    for i, start in enumerate(range(0, len(prose), 340), 1):
        yield "text", f"Text {i}", " ".join(prose[start:start+400])
        if start + 400 >= len(prose):
            break


def parse_pdf(stream, filename, allow_empty=False):
    stream.seek(0)
    items, size = [], 0
    try:
        with pymupdf.open(stream=stream.read(), filetype="pdf") as doc, pdfplumber.open(stream) as pdf:
            if doc.needs_pass or len(doc) > 150:
                raise ValueError("Use an unlocked PDF with at most 150 pages.")
            for number, page in enumerate(doc.pages(), 1):
                with closing(pdf.pages[number-1]) as layout:
                    for kind, label, text in page_items(page, layout):
                        size += len(text)
                        if len(items) >= MAX_ITEMS or size > MAX_CHARS or len(text) > 8000:
                            raise ValueError("This document is too dense. Upload a smaller excerpt.")
                        items.append(dict(file=filename, page=number, block_type=kind,
                                          label=label, text=text))
                pymupdf.TOOLS.store_shrink(100)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Cannot read this PDF. Check that it is valid and unlocked.") from exc
    if not items and not allow_empty:
        raise ValueError("No selectable text found. Scanned PDFs need OCR first.")
    return items


MATH = re.compile(r"\$\$[\s\S]+?\$\$|(?<![\\$])\$(?!\s)[^$\n]+?(?<!\s)\$")
OPERATORS = re.compile(r"[=∑∫√∞≈≤≥∏±≠∂∇→^_]|\\(?:frac|lim|sum|int)|\blim\b")


def equation_layout(page):
    """Retain baselines, sizes and fraction bars around mathematical expressions."""
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
    spans = [s for b in blocks for line in b.get("lines", []) for s in line["spans"]]
    rows = [s["origin"][1] for s in spans
            if OPERATORS.search(s["text"]) or s["flags"] & 1 or "math" in s["font"].lower()]
    if not rows:
        return {}
    positions = [(s["text"], round(s["origin"][0], 2), round(s["origin"][1], 2), round(s["size"], 2))
                 for s in spans if any(abs(y - s["origin"][1]) < 36 for y in rows)]
    bars = []
    for path in page.get_drawings():
        rect = path["rect"]
        if rect.height < 2 and rect.width > 2 and any(abs(y - rect.y0) < 36 for y in rows):
            bars.append(tuple(rect))
    # Original strips preserve even non-Unicode glyphs and complex vertical layout.
    regions = []
    for y in sorted(rows):
        if regions and regions[-1][1] >= y - 38:
            regions[-1][1] = round(y + 38)
        else:
            regions.append([round(y - 38), round(y + 38)])
    return {"text_x_baseline_size": positions[:300], "horizontal_rules": bars[:100],
            "regions": regions}
