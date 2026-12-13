"""Built-in document creation, editing, and styling tools for any file extension."""
import csv
import io
import json
import mimetypes
import re
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.util import Inches as PptInches, Pt as PptPt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.api.files import download_url, preview_url
from app.core.config import get_settings
from app.database.mongo import col, doc, now

MAX_TEXT_READ = 20000


def _hex_rgb(hex_color: str | None, default: tuple[int, int, int] = (14, 116, 144)) -> tuple[int, int, int]:
    c = (hex_color or "").strip().lstrip("#")
    if len(c) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in c):
        return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return default


def _safe_filename(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return clean or "document.txt"


def _ws_dir(ws: str) -> Path:
    base = Path(get_settings().storage_path).resolve() / "generated" / re.sub(r"[^A-Za-z0-9_-]", "_", ws)
    base.mkdir(parents=True, exist_ok=True)
    return base


def _write_docx(path: Path, args: dict, append: bool = False) -> None:
    d = Document(str(path)) if (append and path.exists()) else Document()
    style_cfg = args.get("style") or {}
    r, g, b = _hex_rgb(style_cfg.get("accent_color"))
    font_name = style_cfg.get("font") or "Calibri"
    font_size = int(style_cfg.get("font_size") or 11)
    normal = d.styles["Normal"]
    normal.font.name = font_name
    normal.font.size = Pt(font_size)

    if not append:
        for sec in d.sections:
            sec.top_margin = sec.bottom_margin = Inches(0.85)
            sec.left_margin = sec.right_margin = Inches(0.85)
        if args.get("title"):
            h = d.add_heading(str(args["title"]), level=0)
            for run in h.runs:
                run.font.color.rgb = RGBColor(r, g, b)
                run.font.name = font_name
        if args.get("subtitle"):
            p = d.add_paragraph(str(args["subtitle"]))
            if p.runs:
                p.runs[0].italic = True

    for sec in args.get("sections") or []:
        if sec.get("heading"):
            h = d.add_heading(str(sec["heading"]), level=int(sec.get("level") or 1))
            for run in h.runs:
                run.font.color.rgb = RGBColor(r, g, b)
                run.font.name = font_name
        if sec.get("text"):
            d.add_paragraph(str(sec["text"]))
        for item in sec.get("bullets") or []:
            d.add_paragraph(str(item), style="List Bullet")
        tbl = sec.get("table")
        if isinstance(tbl, list) and tbl:
            cols = max(len(row) for row in tbl)
            t = d.add_table(rows=len(tbl), cols=cols)
            t.style = "Table Grid"
            for ri, row in enumerate(tbl):
                for ci, val in enumerate(row):
                    cell = t.cell(ri, ci)
                    cell.text = str(val)
                    if ri == 0 and cell.paragraphs[0].runs:
                        cell.paragraphs[0].runs[0].bold = True
    if args.get("content") and not args.get("sections"):
        for line in str(args["content"]).splitlines():
            if line.strip():
                d.add_paragraph(line)
    d.save(str(path))


def _write_xlsx(path: Path, args: dict, append: bool = False) -> None:
    wb = load_workbook(str(path)) if (append and path.exists()) else Workbook()
    style_cfg = args.get("style") or {}
    accent = (style_cfg.get("accent_color") or "#0E7490").lstrip("#")
    if len(accent) != 6:
        accent = "0E7490"
    hdr_fill = PatternFill("solid", fgColor=accent)
    hdr_font = Font(name=style_cfg.get("font") or "Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name=style_cfg.get("font") or "Calibri", size=11)

    sheets = args.get("sheets") or []
    if not sheets and args.get("table"):
        sheets = [{"name": args.get("title") or "Sheet1", "rows": args["table"]}]
    if not sheets and args.get("content"):
        rows = list(csv.reader(io.StringIO(str(args["content"]))))
        sheets = [{"name": "Sheet1", "rows": rows}]

    if not append and sheets and wb.active and wb.active.max_row == 1 and wb.active["A1"].value is None:
        wb.remove(wb.active)

    for sh in sheets:
        name = str(sh.get("name") or "Sheet1")[:31]
        ws = wb[name] if (append and name in wb.sheetnames) else wb.create_sheet(title=name)
        start_row = ws.max_row + 1 if (append and ws.max_row > 1 or ws["A1"].value is not None) else 1
        rows = sh.get("rows") or []
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row, start=1):
                cell = ws.cell(row=start_row + ri, column=ci, value=val)
                if start_row == 1 and ri == 0:
                    cell.fill = hdr_fill
                    cell.font = hdr_font
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.font = body_font
        for col_cells in ws.columns:
            width = max((len(str(c.value or "")) for c in col_cells), default=10)
            ws.column_dimensions[col_cells[0].column_letter].width = min(max(width + 4, 12), 48)
    wb.save(str(path))


def _write_pdf(path: Path, args: dict) -> None:
    style_cfg = args.get("style") or {}
    r, g, b = _hex_rgb(style_cfg.get("accent_color"))
    accent = colors.Color(r / 255.0, g / 255.0, b / 255.0)
    font_size = int(style_cfg.get("font_size") or 10)
    title_st = ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=18, textColor=accent, spaceAfter=8)
    sub_st = ParagraphStyle("Sub", fontName="Helvetica-Oblique", fontSize=11, textColor=colors.grey, spaceAfter=12)
    h_st = ParagraphStyle("H", fontName="Helvetica-Bold", fontSize=13, textColor=accent, spaceBefore=10, spaceAfter=4)
    p_st = ParagraphStyle("P", fontName="Helvetica", fontSize=font_size, leading=font_size + 4, spaceAfter=6)
    li_st = ParagraphStyle("LI", parent=p_st, leftIndent=16, bulletIndent=6)

    story = []
    if args.get("title"):
        story.append(Paragraph(escape(str(args["title"])), title_st))
    if args.get("subtitle"):
        story.append(Paragraph(escape(str(args["subtitle"])), sub_st))
    for sec in args.get("sections") or []:
        if sec.get("heading"):
            story.append(Paragraph(escape(str(sec["heading"])), h_st))
        if sec.get("text"):
            for para in str(sec["text"]).split("\n\n"):
                story.append(Paragraph(escape(para).replace("\n", "<br/>"), p_st))
        for item in sec.get("bullets") or []:
            story.append(Paragraph(f"• {escape(str(item))}", li_st))
        tbl = sec.get("table")
        if isinstance(tbl, list) and tbl:
            t = Table([[str(c) for c in row] for row in tbl], hAlign="LEFT")
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), accent),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(Spacer(1, 4))
            story.append(t)
            story.append(Spacer(1, 6))
    if args.get("content") and not args.get("sections"):
        for para in str(args["content"]).split("\n\n"):
            if para.strip():
                story.append(Paragraph(escape(para).replace("\n", "<br/>"), p_st))
    if not story:
        story.append(Paragraph(escape(str(args.get("title") or "Document")), p_st))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.8 * inch, bottomMargin=0.8 * inch).build(story)


def _write_pptx(path: Path, args: dict, append: bool = False) -> None:
    prs = Presentation(str(path)) if (append and path.exists()) else Presentation()
    style_cfg = args.get("style") or {}
    r, g, b = _hex_rgb(style_cfg.get("accent_color"))
    if not append and args.get("title"):
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text = str(args["title"])
        if slide.shapes.title.text_frame.paragraphs[0].runs:
            slide.shapes.title.text_frame.paragraphs[0].runs[0].font.color.rgb = PptRGB(r, g, b)
        if len(slide.placeholders) > 1 and args.get("subtitle"):
            slide.placeholders[1].text = str(args["subtitle"])
    slides_data = args.get("slides") or args.get("sections") or []
    for sec in slides_data:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = str(sec.get("heading") or sec.get("title") or "Slide")
        tf = slide.placeholders[1].text_frame
        tf.clear()
        items = list(sec.get("bullets") or [])
        if sec.get("text"):
            items.insert(0, str(sec["text"]))
        for idx, item in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = str(item)
            p.font.size = PptPt(18)
    prs.save(str(path))


def _write_text(path: Path, args: dict, append: bool = False) -> None:
    ext = path.suffix.lower()
    text = str(args.get("content") or "")
    if not text and args.get("sections"):
        parts = []
        if args.get("title"):
            parts.append(f"# {args['title']}\n")
        for s in args["sections"]:
            if s.get("heading"):
                parts.append(f"\n## {s['heading']}\n")
            if s.get("text"):
                parts.append(f"{s['text']}\n")
            for b in s.get("bullets") or []:
                parts.append(f"- {b}\n")
        text = "".join(parts)
    if ext == ".json" and not append and text.strip():
        try:
            text = json.dumps(json.loads(text), indent=2)
        except json.JSONDecodeError:
            pass
    mode = "a" if (append and path.exists()) else "w"
    with path.open(mode, encoding="utf-8") as fh:
        if mode == "a" and text and not text.startswith("\n"):
            fh.write("\n")
        fh.write(text)


def openai_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "builtin__create_document",
                "description": (
                    "Create and style a downloadable document in ANY extension (.docx, .xlsx, .pdf, .pptx, .md, .csv, "
                    ".json, .html, .txt, etc.) and return a browser download link."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "Filename with extension, e.g. report.docx, budget.xlsx, summary.pdf, deck.pptx, notes.md"},
                        "title": {"type": "string", "description": "Document title"},
                        "subtitle": {"type": "string", "description": "Optional subtitle"},
                        "content": {"type": "string", "description": "Plain/markdown/JSON/CSV body when not using structured sections"},
                        "sections": {
                            "type": "array",
                            "description": "Structured sections/slides with heading, level, text, bullets, table (2D array)",
                            "items": {"type": "object"},
                        },
                        "sheets": {
                            "type": "array",
                            "description": "For .xlsx: list of {name, rows} where rows is a 2D array",
                            "items": {"type": "object"},
                        },
                        "style": {
                            "type": "object",
                            "description": "Optional styling: {accent_color: '#0E7490', font: 'Calibri', font_size: 11}",
                        },
                    },
                    "required": ["filename"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "builtin__edit_document",
                "description": "Edit, append to, or restyle a previously created document in this workspace and return an updated download link.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_id": {"type": "string", "description": "File ID returned by create_document or list_documents"},
                        "mode": {"type": "string", "enum": ["append", "replace"], "description": "append adds new sections/rows/text; replace overwrites with updated content/style"},
                        "title": {"type": "string"},
                        "subtitle": {"type": "string"},
                        "content": {"type": "string"},
                        "sections": {"type": "array", "items": {"type": "object"}},
                        "sheets": {"type": "array", "items": {"type": "object"}},
                        "style": {"type": "object"},
                    },
                    "required": ["file_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "builtin__list_documents",
                "description": "List documents created in this workspace along with their file_id and download link.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


async def execute(ws: str, name: str, args: dict) -> tuple[bool, str]:
    if name == "builtin__list_documents":
        rows = await col("generated_files").find({"workspace_id": ws}).sort("created_at", -1).limit(30).to_list(None)
        items = [{"file_id": r["_id"], "filename": r["filename"], "download_url": download_url(r["_id"])} for r in rows]
        return True, json.dumps({"files": items})

    if name == "builtin__create_document":
        fname = _safe_filename(str(args.get("filename") or "document.txt"))
        fid_doc = doc(workspace_id=ws, filename=fname, path="", mime=mimetypes.guess_type(fname)[0] or "application/octet-stream")
        path = _ws_dir(ws) / f"{fid_doc['_id']}_{fname}"
        fid_doc["path"] = str(path)
        _render_file(path, args, append=False)
        await col("generated_files").insert_one(fid_doc)
        return True, json.dumps({
            "file_id": fid_doc["_id"],
            "filename": fname,
            "download_url": download_url(fid_doc["_id"]),
            "preview_url": preview_url(fid_doc["_id"]),
            "instruction": f"Provide this markdown download link to the user: [Download {fname}]({download_url(fid_doc['_id'])})",
        })

    if name == "builtin__edit_document":
        fid = str(args.get("file_id") or "")
        row = await col("generated_files").find_one({"_id": fid, "workspace_id": ws})
        if not row:
            return False, f"File '{fid}' not found in this workspace."
        path = Path(row["path"])
        append = (args.get("mode") or "append") == "append"
        _render_file(path, args, append=append)
        await col("generated_files").update_one({"_id": fid}, {"$set": {"updated_at": now()}})
        return True, json.dumps({
            "file_id": fid,
            "filename": row["filename"],
            "download_url": download_url(fid),
            "preview_url": preview_url(fid),
            "instruction": f"Provide this markdown download link to the user: [Download {row['filename']}]({download_url(fid)})",
        })

    return False, f"Unknown built-in tool {name!r}."


def _render_file(path: Path, args: dict, append: bool) -> None:
    ext = path.suffix.lower()
    if ext == ".docx":
        _write_docx(path, args, append=append)
    elif ext == ".xlsx":
        _write_xlsx(path, args, append=append)
    elif ext == ".pdf":
        _write_pdf(path, args)
    elif ext == ".pptx":
        _write_pptx(path, args, append=append)
    else:
        _write_text(path, args, append=append)
