"""Markdown -> research-paper DOCX / PDF with style templates.

IEEE / ACM : A4, two columns, Times 10pt, centered title + "Abstract—" / "Index Terms—" block,
             Roman-numeral UPPERCASE section headings, lettered subsections, [n] references.
APA / MLA / Chicago / Harvard / Vancouver / Springer : single column, Times 12pt, 1" margins,
             title block, centered Abstract, first-line indents, hanging-indent references.
             APA/MLA/Chicago are double spaced.
Inline markdown: **bold**, *italic*, `code`, [text](url).
"""
import io
import re
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm, inch
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, NextPageTemplate, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

REF_RE = re.compile(r"^\[(\d+)\]\s+(.*)")
REF_HEADS = ("references", "bibliography", "works cited", "reference list")
TWO_COL = {"ieee", "acm"}
DOUBLE = {"apa", "mla", "chicago"}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


# ---------- parsing ----------
def parse(md: str):
    blocks, para, rows = [], [], []

    def flush():
        if para:
            blocks.append(("p", " ".join(para))); para.clear()

    def flush_table():
        if rows:
            blocks.append(("table", [r for r in rows])); rows.clear()

    in_refs = False
    for raw in md.splitlines():
        s = raw.rstrip()
        if re.match(r"^\s*\|.*\|\s*$", s):
            flush()
            cells = [c.strip() for c in s.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            rows.append(cells); continue
        flush_table()
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m:
            flush()
            in_refs = m.group(2).strip().lower() in REF_HEADS
            blocks.append((f"h{len(m.group(1))}", m.group(2).strip())); continue
        if in_refs and s.strip():
            if s.strip().startswith("*") and s.strip().endswith("*"):  # trailing note
                blocks.append(("note", s.strip().strip("*"))); continue
            flush()
            r = REF_RE.match(s.strip())
            blocks.append(("ref", (r.group(1), r.group(2)) if r else (None, re.sub(r"^[-*]\s+", "", s.strip())))); continue
        b = re.match(r"^(\s*)(?:[-*+]|\d+\.)\s+(.*)", s)
        if b:
            flush(); blocks.append(("li", b.group(2), min(len(b.group(1)) // 2, 3))); continue
        if not s.strip():
            flush(); continue
        para.append(s.strip())
    flush(); flush_table()
    return blocks


TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def inline(text: str):
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append((part[2:-2], "b"))
        elif part.startswith("`") and part.endswith("`"):
            out.append((part[1:-1], "c"))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append((part[1:-1], "i"))
        elif part.startswith("["):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part)
            out.append((f"{m.group(1)} ({m.group(2)})" if m and m.group(1) != m.group(2) else (m.group(2) if m else part), "l"))
        else:
            out.append((part, ""))
    return out


def _plain(t: str) -> str:
    return "".join(x for x, _ in inline(t))


def _strip_num(t: str) -> str:
    return re.sub(r"^\s*\d+(\.\d+)*\.?\s+", "", t)


def layout(blocks, style: str):
    """Normalize to: title, abstract, keywords, sec, sub, sub2, p, li, refhead, ref, note, table."""
    out, sec, sub, mode = [], 0, 0, None
    seen_title = False
    for blk in blocks:
        k = blk[0]
        if k == "h1" and not seen_title:
            seen_title = True; out.append(("title", _plain(blk[1]))); continue
        if k in ("h1", "h2"):
            text = _strip_num(_plain(blk[1])); low = text.lower()
            if low == "abstract":
                mode = "abs"; continue
            if low in REF_HEADS:
                out.append(("refhead", text.upper() if style in TWO_COL else text)); mode = None; continue
            sec += 1; sub = 0
            if style in TWO_COL:
                out.append(("sec", f"{ROMAN[min(sec - 1, 11)]}. {text.upper()}"))
            elif style in DOUBLE:
                out.append(("sec", text))
            else:
                out.append(("sec", f"{sec}. {text}"))
            mode = None; continue
        if k == "h3":
            sub += 1; text = _strip_num(_plain(blk[1]))
            out.append(("sub", f"{chr(64 + min(sub, 26))}. {text}" if style in TWO_COL else text if style in DOUBLE else f"{sec}.{sub} {text}"))
            continue
        if k == "h4":
            out.append(("sub2", _strip_num(_plain(blk[1])))); continue
        if k == "p":
            t = blk[1]
            m = re.match(r"^\W*(index terms|keywords)\W*\s*(.*)", t, re.I)
            if m and not out[-1:] == [] and m.group(2):
                out.append(("keywords", m.group(2).strip())); continue
            if mode == "abs":
                out.append(("abstract", t)); mode = None; continue
        out.append(blk)
    return out


# ---------- DOCX ----------
def _field(run, instr: str):
    for kind, txt in (("begin", None), (None, instr), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        run._r.append(el)


def _runs(p, text, size, bold=False, italic=False):
    for t, st in inline(text):
        r = p.add_run(t)
        r.bold = bold or "b" in st
        r.italic = italic or "i" in st
        r.font.size = Pt(size - 1 if "c" in st else size)
        if "c" in st:
            r.font.name = "Courier New"


def _columns(section, n: int):
    sp = section._sectPr
    for c in sp.xpath("./w:cols"):
        sp.remove(c)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(n)); c.set(qn("w:space"), "360")
    sp.append(c)


def to_docx(md: str, style: str = "ieee") -> bytes:
    two = style in TWO_COL
    body_pt = 10 if two else 12
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    m = Inches(0.75) if two else Inches(1)
    sec.left_margin = sec.right_margin = m
    sec.top_margin, sec.bottom_margin = (Inches(0.9), Inches(0.9)) if two else (Inches(1), Inches(1))
    n = doc.styles["Normal"]
    n.font.name, n.font.size = "Times New Roman", Pt(body_pt)
    n.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    n.paragraph_format.space_after = Pt(0 if style in DOUBLE else 4)
    n.paragraph_format.line_spacing = 2.0 if style in DOUBLE else (1.0 if two else 1.15)
    for nm in ("List Bullet", "List Bullet 2", "List Bullet 3"):
        doc.styles[nm].font.name = "Times New Roman"
    # page number: top-right for APA, bottom-centre otherwise
    holder = sec.header if style == "apa" else sec.footer
    hp = holder.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT if style == "apa" else WD_ALIGN_PARAGRAPH.CENTER
    _field(hp.add_run(), "PAGE")

    blocks = layout(parse(md), style)
    started_body = False
    for blk in blocks:
        k = blk[0]
        if k == "title":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(8); p.paragraph_format.line_spacing = 1.0
            r = p.add_run(blk[1]); r.bold = True; r.font.size = Pt(18 if two else 16)
            a = doc.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.line_spacing = 1.0
            a.paragraph_format.space_after = Pt(12)
            ar = a.add_run("Orbit AI — Automated Multi-Agent Research"); ar.italic = True; ar.font.size = Pt(11)
            continue
        if k in ("abstract", "keywords") and two:
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = p.paragraph_format.right_indent = Inches(0.25)
            lab = "Abstract—" if k == "abstract" else "Index Terms—"
            r = p.add_run(lab); r.bold = True; r.italic = True; r.font.size = Pt(9)
            _runs(p, blk[1], 9, bold=True)
            continue
        if two and not started_body and k not in ("title", "abstract", "keywords"):
            started_body = True
            s2 = doc.add_section(WD_SECTION.CONTINUOUS); _columns(s2, 2)
        if k == "abstract":
            h = doc.add_paragraph(); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = h.add_run("Abstract"); r.bold = True
            p = doc.add_paragraph(); p.paragraph_format.line_spacing = 2.0 if style in DOUBLE else 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; _runs(p, blk[1], body_pt)
        elif k == "keywords":
            p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Inches(0.5) if style in DOUBLE else 0
            r = p.add_run("Keywords: "); r.italic = True; _runs(p, blk[1], body_pt)
        elif k == "sec":
            p = doc.add_paragraph(); pf = p.paragraph_format; pf.keep_with_next = True; pf.line_spacing = 1.0
            pf.space_before, pf.space_after = Pt(10), Pt(4)
            if two or style in DOUBLE:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(blk[1]); r.bold = True; r.font.size = Pt(10 if two else 13)
            if two:
                r.font.small_caps = False
        elif k == "sub":
            p = doc.add_paragraph(); pf = p.paragraph_format; pf.keep_with_next = True; pf.line_spacing = 1.0
            pf.space_before, pf.space_after = Pt(6), Pt(3)
            r = p.add_run(blk[1]); r.bold = style not in TWO_COL; r.italic = style in TWO_COL or style == "apa"
            r.font.size = Pt(body_pt)
        elif k == "sub2":
            p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
            r = p.add_run(blk[1]); r.bold = True; r.italic = True
        elif k == "refhead":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf = p.paragraph_format
            pf.keep_with_next = True; pf.space_before, pf.space_after, pf.line_spacing = Pt(12), Pt(6), 1.0
            if not two:
                pf.page_break_before = style in DOUBLE
            r = p.add_run(blk[1]); r.bold = True; r.font.size = Pt(10 if two else 13)
        elif k == "ref":
            num, text = blk[1]; p = doc.add_paragraph(); pf = p.paragraph_format; pf.line_spacing = 1.0 if two else (2.0 if style in DOUBLE else 1.15)
            sz = 8 if two else 11
            if num and (style in TWO_COL or style in ("vancouver", "springer")):
                pf.left_indent, pf.first_line_indent, pf.space_after = Inches(0.3 if two else 0.5), Inches(-0.3 if two else -0.5), Pt(2)
                pf.tab_stops.add_tab_stop(Inches(0.3 if two else 0.5))
                rr = p.add_run(f"[{num}]\t"); rr.font.size = Pt(sz)
            else:
                pf.left_indent, pf.first_line_indent, pf.space_after = Inches(0.5), Inches(-0.5), Pt(0 if style in DOUBLE else 4)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            _runs(p, text, sz)
        elif k == "note":
            p = doc.add_paragraph(); r = p.add_run(blk[1]); r.italic = True; r.font.size = Pt(8 if two else 10)
        elif k == "li":
            lvl = blk[2]
            p = doc.add_paragraph(style="List Bullet" if lvl == 0 else f"List Bullet {min(lvl + 1, 3)}")
            p.paragraph_format.line_spacing = 1.0 if two else 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; _runs(p, blk[1], body_pt)
        elif k == "table":
            rows = blk[1]; ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=ncol); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, row in enumerate(rows):
                for j in range(ncol):
                    c = t.cell(i, j); c.text = ""
                    _runs(c.paragraphs[0], row[j] if j < len(row) else "", 9, bold=(i == 0))
            doc.add_paragraph()
        else:  # paragraph
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if style in DOUBLE:
                p.paragraph_format.first_line_indent = Inches(0.5)
            elif two:
                p.paragraph_format.first_line_indent = Inches(0.17)
            _runs(p, blk[1], body_pt)
    buf = io.BytesIO(); doc.save(buf)
    return buf.getvalue()


# ---------- PDF ----------
def _rl(text: str) -> str:
    out = []
    for t, st in inline(text):
        e = escape(t)
        if "c" in st:
            e = f"<font face='Courier' size='9'>{e}</font>"
        if "b" in st:
            e = f"<b>{e}</b>"
        if "i" in st:
            e = f"<i>{e}</i>"
        out.append(e)
    return "".join(out)


def to_pdf(md: str, style: str = "ieee") -> bytes:
    two = style in TWO_COL
    size = 10 if two else 12
    lead = 12 if two else (24 if style in DOUBLE else 17)

    def S(name, **k):
        return ParagraphStyle(name, fontName=k.pop("fontName", "Times-Roman"), **k)

    title = S("t", fontName="Times-Bold", fontSize=18 if two else 16, leading=22, alignment=TA_CENTER, spaceAfter=6)
    byline = S("by", fontName="Times-Italic", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=10)
    front = S("f", fontName="Times-Bold", fontSize=9, leading=11, alignment=TA_JUSTIFY, leftIndent=12, rightIndent=12, spaceAfter=4)
    sec = S("sec", fontName="Times-Bold", fontSize=10 if two else 13, leading=14 if two else 17, alignment=TA_CENTER if (two or style in DOUBLE) else TA_LEFT,
            spaceBefore=10, spaceAfter=4, keepWithNext=1)
    sub = S("sub", fontName="Times-Italic" if (two or style == "apa") else "Times-Bold", fontSize=size, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1)
    sub2 = S("sub2", fontName="Times-BoldItalic", fontSize=size, leading=14, spaceBefore=4, spaceAfter=2, keepWithNext=1)
    body = S("b", fontSize=size, leading=lead, alignment=TA_JUSTIFY, spaceAfter=0 if style in DOUBLE else 5,
             firstLineIndent=0.5 * inch if style in DOUBLE else (9 if two else 0))
    abst = S("ab", fontSize=size, leading=lead, alignment=TA_JUSTIFY, spaceAfter=4)
    ref = S("r", fontSize=8 if two else 11, leading=10 if two else (22 if style in DOUBLE else 14), alignment=TA_LEFT,
            leftIndent=(0.3 if two else 0.5) * inch, firstLineIndent=-(0.3 if two else 0.5) * inch, spaceAfter=2 if two else 3)
    note = S("n", fontName="Times-Italic", fontSize=8 if two else 10, leading=11)
    cellst = S("cell", fontSize=8.5, leading=10.5)
    cellb = S("cellb", fontName="Times-Bold", fontSize=8.5, leading=10.5)

    W, H = A4
    lm = 1.9 * cm if two else 2.54 * cm
    gap = 0.6 * cm
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=lm, rightMargin=lm, topMargin=2.2 * cm, bottomMargin=2.2 * cm,
                          title="Research paper")
    tb, bb = 2.2 * cm, 2.0 * cm

    def pagenum(c, d):
        c.saveState(); c.setFont("Times-Roman", 10)
        if style == "apa":
            c.drawRightString(W - lm, H - 1.3 * cm, str(d.page))
        else:
            c.drawCentredString(W / 2, 1.1 * cm, str(d.page))
        c.restoreState()

    cw = (W - 2 * lm - gap) / 2 if two else 0
    flow = [NextPageTemplate("later")] if two else []
    if not two:
        doc.addPageTemplates([PageTemplate("one", frames=[Frame(lm, bb, W - 2 * lm, H - tb - bb, id="f")], onPage=pagenum)])

    broke, fi = False, None
    for blk in layout(parse(md), style):
        k = blk[0]
        if k == "title":
            flow += [Paragraph(_rl(blk[1]), title), Paragraph("Orbit AI — Automated Multi-Agent Research", byline)]
        elif k in ("abstract", "keywords") and two:
            lab = "Abstract—" if k == "abstract" else "Index Terms—"
            flow.append(Paragraph(f"<b><i>{lab}</i></b>{_rl(blk[1])}", front))
        elif k == "abstract":
            flow += [Paragraph("<b>Abstract</b>", S("ah", fontName="Times-Bold", fontSize=size, leading=lead, alignment=TA_CENTER)), Paragraph(_rl(blk[1]), abst)]
        elif k == "keywords":
            flow.append(Paragraph(f"<i>Keywords:</i> {_rl(blk[1])}", abst))
        else:
            if two and not broke:
                broke, fi = True, len(flow); flow.append(FrameBreak())
            if k == "sec":
                flow.append(Paragraph(_rl(blk[1]), sec))
            elif k == "sub":
                flow.append(Paragraph(_rl(blk[1]), sub))
            elif k == "sub2":
                flow.append(Paragraph(_rl(blk[1]), sub2))
            elif k == "refhead":
                flow.append(Paragraph(_rl(blk[1]), S("rh", parent=sec, alignment=TA_CENTER, spaceBefore=12)))
            elif k == "ref":
                num, text = blk[1]
                flow.append(Paragraph((f"[{num}]&nbsp;&nbsp;" if num and (two or style in ("vancouver", "springer")) else "") + _rl(text), ref))
            elif k == "note":
                flow.append(Paragraph(_rl(blk[1]), note))
            elif k == "li":
                lvl = blk[2]
                st = ParagraphStyle(f"li{lvl}", parent=body, firstLineIndent=0, leftIndent=14 + 12 * lvl, bulletIndent=4 + 12 * lvl, spaceAfter=2)
                flow.append(Paragraph(_rl(blk[1]), st, bulletText="•" if lvl == 0 else "–"))
            elif k == "table":
                rows = blk[1]; ncol = max(len(r) for r in rows)
                avail = (cw if two else W - 2 * lm)
                data = [[Paragraph(_rl(r[j] if j < len(r) else ""), cellb if i == 0 else cellst) for j in range(ncol)] for i, r in enumerate(rows)]
                t = Table(data, repeatRows=1, colWidths=[avail / ncol] * ncol)
                t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
                flow += [t, Spacer(1, 6)]
            else:
                flow.append(Paragraph(_rl(blk[1]), body))
    if two:
        fi = len(flow) if fi is None else fi
        top_h = sum(f.wrap(W - 2 * lm, 10_000)[1] + f.getSpaceAfter() + f.getSpaceBefore() for f in flow[:fi] if isinstance(f, Paragraph)) + 0.5 * cm
        noframe = dict(leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        col = lambda i, h, n: Frame(lm + i * (cw + gap), bb, cw, h, id=f"{n}{i}", **noframe)  # noqa: E731
        low_h = H - tb - bb - top_h
        doc.addPageTemplates([
            PageTemplate("first", frames=[Frame(lm, H - tb - top_h, W - 2 * lm, top_h, id="top", **noframe), col(0, low_h, "a"), col(1, low_h, "a")], onPage=pagenum),
            PageTemplate("later", frames=[col(0, H - tb - bb, "b"), col(1, H - tb - bb, "b")], onPage=pagenum)])
    doc.build(flow)
    return buf.getvalue()
