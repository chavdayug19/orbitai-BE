"""Extract plain text from uploaded files. Raises ValueError for unsupported / unreadable files."""
import csv
import io
import json

TEXT_EXT = (".txt", ".md", ".markdown", ".csv", ".json", ".log", ".xml", ".yaml", ".yml", ".tsv", ".rst", ".ini")
SUPPORTED = (".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm") + TEXT_EXT


def extract(name: str, raw: bytes) -> str:
    n = name.lower()
    try:
        if n.endswith(".pdf"):
            from pypdf import PdfReader
            r = PdfReader(io.BytesIO(raw))
            if r.is_encrypted:
                raise ValueError("PDF is password-protected.")
            text = "\n\n".join((p.extract_text() or "") for p in r.pages)
            if not text.strip():
                raise ValueError("No text found in PDF (scanned image? OCR is not supported).")
            return text
        if n.endswith(".docx"):
            from docx import Document
            d = Document(io.BytesIO(raw))
            parts = [p.text for p in d.paragraphs]
            for t in d.tables:
                parts += [" | ".join(c.text for c in row.cells) for row in t.rows]
            return "\n\n".join(parts)
        if n.endswith(".pptx"):
            from pptx import Presentation
            out = []
            for i, s in enumerate(Presentation(io.BytesIO(raw)).slides, 1):
                out.append(f"Slide {i}\n" + "\n".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame))
            return "\n\n".join(out)
        if n.endswith(".xlsx"):
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
            out = []
            for ws in wb.worksheets:
                rows = ("\t".join("" if v is None else str(v) for v in r) for r in ws.iter_rows(values_only=True))
                out.append(f"Sheet {ws.title}\n" + "\n".join(rows))
            return "\n\n".join(out)
        if n.endswith((".html", ".htm")):
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(raw.decode("utf-8", errors="ignore"), "html.parser")
            for t in soup(["script", "style", "noscript"]):
                t.decompose()
            return soup.get_text("\n")
        if n.endswith(TEXT_EXT):
            text = raw.decode("utf-8", errors="ignore")
            if n.endswith(".json"):
                try:
                    text = json.dumps(json.loads(text), indent=1, ensure_ascii=False)
                except ValueError:
                    pass
            elif n.endswith((".csv", ".tsv")):
                rows = csv.reader(io.StringIO(text), delimiter="\t" if n.endswith(".tsv") else ",")
                text = "\n".join(" | ".join(r) for r in rows)
            return text
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - corrupt file
        raise ValueError(f"Could not read {name}: {type(e).__name__}") from e
    raise ValueError("Unsupported file type. Supported: " + " ".join(SUPPORTED))
