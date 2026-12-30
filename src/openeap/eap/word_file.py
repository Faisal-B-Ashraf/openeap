"""The draft EAP as a Word file: a title page, contents and signatures as FEMA P-64 (2013) asks for them, the date of the draft on every page, tables whose columns fit what stands in them, and maps that fit
the page. What somebody has written into the last draft is never lost.

Word cuts off a picture that is higher than the page and says nothing, and it breaks a word anywhere where its column is narrower. So both are measured here."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlsplit

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from ..plain import whole

PAGE, MARGIN, PLATE_MARGIN = (8.5, 11.0), 1.0, 0.5  # in; the second margin is for pages that hold one map
CAPTION, FOOTER, HEADING = 0.45, 0.35, 1.3  # in: a caption, the foot of a page, and a heading with the text below it
PLATE = 1.2  # a picture that is so many times as high as it is wide gets a page of its own
LETTER = 0.0071  # width of a letter, in, for each point of its size (Calibri, a little on the safe side)
CELL = 0.17  # in, the empty edges of a cell
STEP = 0.05  # in
FORM = 0.36  # in, the height of a row that is filled in by hand
BLANK = 24  # letters that an empty field of a form has room for
WHOLE = 12  # a table with no more rows than this stays on one page
SENTENCE = 45  # letters: a first column with longer texts is not printed bold
URL = re.compile(r"https?://[^\s<>|\"]*[^\s<>|\".,;:)]")
NUMBER = re.compile(r"[-+]?[\d.,:]*\d( ?(ft|cfs|minutes|%|hr))?|-|not reached|")
BLUE = "0563C1"
WRITER = "OpenEAP"


def write(parts: Sequence[tuple[str, list, bool]], path: Path, title: str, said: str, facts: Sequence[Sequence[str]], foot: str, author: str) -> Path:
    """parts: name of each part of the EAP, its blocks (build.default_sections), and whether it begins on a new page. facts: the rows of the title page. foot: what stands at the bottom of every page beside
    the page's number."""
    doc = Document()
    about = doc.core_properties
    about.title, about.author, about.comments = " ".join(title.split()), author, ""
    about.last_modified_by, about.revision, about.created = WRITER, 1, datetime.now(timezone.utc)
    about.modified = about.created
    for name, size in (("Normal", 10.5), ("Caption", 9.5)):
        doc.styles[name].font.name, doc.styles[name].font.size = "Calibri", Pt(size)
    doc.styles["Normal"].paragraph_format.space_after = Pt(7)
    first = doc.sections[0]
    first.page_width, first.page_height = Inches(PAGE[0]), Inches(PAGE[1])
    _margins(first, MARGIN)
    _footer(first, foot)
    doc.add_heading(title, 0)
    r = doc.add_paragraph().add_run(said)
    r.bold, r.font.color.rgb = True, RGBColor(0xC5, 0x30, 0x30)
    _table(doc, [], facts)
    marks: dict[str, str] = {}
    doc.add_page_break()
    _contents(doc, [e for name, blocks, _ in parts for e in [(1, name), *((2, b[1]) if b[0] == "h3" else (3, b[2]) for b in blocks if b[0] in ("h3", "img"))]], marks)
    for i, (name, blocks, fresh) in enumerate(parts):
        head = doc.add_heading(name, 1)
        head.paragraph_format.page_break_before = fresh or i == 0
        _mark(head, name, marks)
        _blocks(doc, blocks, marks)
    whole(path, lambda f: doc.save(str(f)))
    return path


def changed(path: Path) -> bool:
    """Whether somebody has saved this file since OpenEAP wrote it. Word, and every other program that writes such files, counts the revisions or puts its user's name in."""
    try:
        about = Document(str(path)).core_properties
        return about.revision != 1 or not (about.last_modified_by == WRITER or about.modified.year == 2013)  # OpenEAP 0.12.1 and older left the date of python-docx's empty file in it
    except PackageNotFoundError:
        return path.exists()
    except Exception:  # noqa: BLE001 - what can't be read is not as OpenEAP wrote it
        return True


def _blocks(doc, blocks: list, marks: dict[str, str]) -> None:
    plate = False
    for i, b in enumerate(blocks):
        before, after = blocks[i - 1][0] if i else "", blocks[i + 1][0] if i + 1 < len(blocks) else ""
        large = b[0] == "img" and _shape(b[1]) > PLATE
        next_plate = (large and plate) or None
        if large != plate:
            _margins(doc.add_section(WD_SECTION.NEW_PAGE), PLATE_MARGIN if large else MARGIN)
        plate = large
        if b[0] == "p":
            p = doc.add_paragraph()
            _write(p, b[1])
            p.paragraph_format.keep_with_next = after in ("table", "form")
        elif b[0] == "h3":
            h = doc.add_heading(b[1], 2)
            h.paragraph_format.page_break_before = after == "form" and i > 0
            _mark(h, b[1], marks)
        elif b[0] == "bullets":
            for x in b[1]:
                _write(doc.add_paragraph(style="List Bullet"), x)
        elif b[0] == "img":
            _picture(doc, b[1], b[2], PLATE_MARGIN if large else MARGIN, 0.0 if large or before == "img" else HEADING, marks).paragraph_format.page_break_before = next_plate
        elif b[0] in ("table", "form"):
            _table(doc, b[1], b[2], FORM if b[0] == "form" else 0.0)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
    if plate:
        _margins(doc.add_section(WD_SECTION.NEW_PAGE), MARGIN)


def _margins(section, edge: float) -> None:
    section.left_margin = section.right_margin = section.top_margin = Inches(edge)
    section.bottom_margin, section.footer_distance = Inches(max(edge, PLATE_MARGIN + FOOTER)), Inches(0.4)


def _shape(path) -> float:
    """The height of a picture, in its widths."""
    im = Image.from_file(str(path))
    return im.px_height / im.px_width


def _picture(doc, path, caption: str, edge: float, taken: float, marks: dict[str, str]):
    """As wide as the text, or as high as the page has room for, with its caption on the same page. taken: what the text above it takes. Gives the picture's paragraph."""
    room = PAGE[1] - edge - max(edge, PLATE_MARGIN + FOOTER) - CAPTION - taken
    doc.add_picture(str(path), width=Inches(min(PAGE[0] - 2 * edge, room / _shape(path))))
    p, below = doc.paragraphs[-1], doc.add_paragraph(caption, style="Caption")
    p.alignment = below.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next, p.paragraph_format.space_after = True, Pt(4)
    level = OxmlElement("w:outlineLvl")  # so that Word's own table of contents finds it, at the third level
    level.set(qn("w:val"), "2")
    below._p.get_or_add_pPr().append(level)
    _mark(below, caption, marks)
    return p


def widths(rows: Sequence[Sequence[str]], total: float, size: float) -> list[float]:
    """How wide each column has to be, in: at least as its longest word, and the rest of the page's width where it saves the most lines."""
    each = LETTER * size
    long = np.array([[len(_shown(x)) * each for x in r] for r in rows])
    n = long.shape[1]
    w = np.array([max((len(q) for i, r in enumerate(rows) for q in re.split(r"[\s-]+" if i else r"\s+", _shown(r[j]))), default=1) * each * 1.05 + CELL for j in range(n)])  # a heading is not broken at its hyphen
    if w.sum() >= total:
        return list(w * total / w.sum())

    def high(q: np.ndarray) -> float:
        return float(np.ceil(np.maximum(long, 1e-9) * 1.04 / (q - CELL)).max(axis=1).sum())

    left = total - w.sum()
    while left > STEP:
        now, best = high(w), (0.0, 0, 0)
        for j in range(n):
            for k in (1, 2, 4, 8, 16, 32):
                if k * STEP <= left:
                    q = w.copy()
                    q[j] += k * STEP
                    best = max(best, ((now - high(q)) / k, -j, k))
        if best[0] <= 0:
            break
        w[-best[1]] += best[2] * STEP
        left -= best[2] * STEP
    return list(w + left / n)


def _table(doc, head: Sequence[str], rows: Sequence[Sequence[str]], least: float = 0.0) -> None:
    """least: height of the rows that somebody fills in by hand."""
    body = [[str(x) for x in r] for r in rows]
    n = len(head) or len(body[0])
    every = ([[str(x) for x in head]] if head else []) + [(r + [""] * n)[:n] for r in body]
    size = 8.5 if n >= 6 else 9.0 if n >= 4 or len(every) > 25 else 10.0
    full = PAGE[0] - 2 * MARGIN
    if least:
        wide = widths([[x or "x" * (12 if head[j].startswith("Date") else BLANK) for j, x in enumerate(r)] for r in every], full, size)
    else:
        whole = sum(max(len(_shown(r[j])) for r in every) * LETTER * size * 1.06 + CELL for j in range(n))  # with every text in one line
        wide = widths(every, min(full, max(whole, full / 2)), size)
    right = [all(NUMBER.fullmatch(r[j]) for r in every[bool(head):]) and any(r[j] == "-" or any(c.isdigit() for c in r[j]) for r in every[bool(head):]) for j in range(n)]
    t = doc.add_table(rows=0, cols=n)
    t.style, t.autofit = "Light Grid Accent 1", False
    look, bold = t._tbl.tblPr.find(qn("w:tblLook")), all(len(r[0]) <= SENTENCE for r in body)
    for k, v in (("w:val", f"{0x0400 + 0x0020 * bool(head) + 0x0080 * bold:04X}"), ("w:firstRow", str(int(bool(head)))), ("w:firstColumn", str(int(bold)))):
        look.set(qn(k), v)
    for col, w in zip(t.columns, wide):
        col.width = Inches(w)
    for i, r in enumerate(every):
        row = t.add_row()
        named = bool(head) and i == 0
        for kind in ("w:cantSplit", *(["w:tblHeader"] if named else [])):
            row._tr.get_or_add_trPr().append(OxmlElement(kind))
        if least and not named:
            row.height, row.height_rule = Inches(least), WD_ROW_HEIGHT_RULE.AT_LEAST
        for j, (cell, x) in enumerate(zip(row.cells, r)):
            cell.width = Inches(wide[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = named or (len(every) <= WHOLE and i < len(every) - 1)
            if right[j]:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            _write(p, x, size)


def _shown(text: str) -> str:
    """A text as it is printed: a web address by its host."""
    return URL.sub(lambda m: _host(m[0]), text)


def _host(url: str) -> str:
    return urlsplit(url).netloc.removeprefix("www.")


def _write(p, text: str, size: float = 0.0) -> None:
    """The text of a paragraph. Web addresses show their host and lead to the whole address."""
    at = 0
    for m in [*URL.finditer(text), None]:
        r = p.add_run(text[at:m.start() if m else len(text)])
        if size:
            r.font.size = Pt(size)
        if m:
            _link(p, _host(m[0]), size, url=m[0])
            at = m.end()


def _link(p, shown: str, size: float = 0.0, url: str = "", mark: str = "") -> None:
    h = OxmlElement("w:hyperlink")
    if url:
        h.set(qn("r:id"), p.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    else:
        h.set(qn("w:anchor"), mark)
    r = p.add_run(shown)
    if size:
        r.font.size = Pt(size)
    if url:
        r.font.color.rgb, r.font.underline = RGBColor.from_string(BLUE), True
    p._p.append(h)
    h.append(r._r)


def _field(p, *kinds: str) -> None:
    """Parts of a field, which Word works out by itself: "begin", "separate", "end", or else its text."""
    for k in kinds:
        r = p.add_run()._r
        if k in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), k)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = f" {k} "
        r.append(e)


def _footer(section, foot: str) -> None:
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f"{foot}  |  Page ")
    _field(p, "begin", "PAGE", "separate")
    p.add_run("1")
    _field(p, "end")
    p.add_run(" of ")
    _field(p, "begin", "NUMPAGES", "separate")
    p.add_run("1")
    _field(p, "end")
    for r in p.runs:
        r.font.size, r.font.color.rgb = Pt(8.5), RGBColor(0x59, 0x59, 0x59)


def _contents(doc, entries: Iterable[tuple[int, str]], marks: dict[str, str]) -> None:
    """The parts, the headings below them and the pictures, each leading to its place. It is a table of contents of Word's own, so Word fills in the pages when somebody updates it (F9)."""
    doc.add_paragraph("Contents", style="TOC Heading")
    entries = list(entries)
    for i, (level, text) in enumerate(entries):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent, p.paragraph_format.space_after = Inches(0.25 * (level - 1)), Pt(2)
        if i == 0:
            _field(p, "begin", 'TOC \\o "1-3" \\h \\z \\u', "separate")
        _link(p, text, 10.5 if level == 1 else 9.5, mark=_name(text, marks))
        if i == len(entries) - 1:
            _field(p, "end")


def _name(text: str, marks: dict[str, str]) -> str:
    return marks.setdefault(text, f"_Toc{100001 + len(marks)}")


def _mark(paragraph, text: str, marks: dict[str, str]) -> None:
    """The place that the contents lead to."""
    name = _name(text, marks)
    begin, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    for e in (begin, end):
        e.set(qn("w:id"), name[4:])
    begin.set(qn("w:name"), name)
    paragraph._p.find(qn("w:r")).addprevious(begin)
    paragraph._p.append(end)
