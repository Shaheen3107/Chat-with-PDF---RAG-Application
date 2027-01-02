"""Readers for Word, PowerPoint and text files.

Each reader returns the same thing load_pdf returns: a list of Documents, one per
"page", with metadata {"page": number, "source": display name}. Everything after
loading (chunking, search, the agent) does not care where the pages came from.

Only TEXT is read. Charts, images and drawings inside the files are ignored.
"""
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from pptx import Presentation

# Word and text files have no real pages, so we group blocks of text into
# "pages" of about this many characters.
PAGE_CHARS = 3000


def group_blocks(blocks, display_name, max_chars=PAGE_CHARS):
    """Join text blocks into numbered pages of about max_chars characters."""
    pages, current, size = [], [], 0
    for block in blocks:
        if current and size + len(block) > max_chars:
            pages.append("\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block) + 1
    if current:
        pages.append("\n".join(current))

    return [
        Document(page_content=text, metadata={"page": number, "source": display_name})
        for number, text in enumerate(pages, start=1)
    ]


def load_txt(path, display_name):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    blocks = [line.strip() for line in text.splitlines() if line.strip()]
    return group_blocks(blocks, display_name)


def load_docx(path, display_name):
    doc = DocxDocument(path)
    blocks = []

    # Walk the body in order, so paragraphs and tables stay where they are in the file.
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            text = Paragraph(child, doc).text.strip()
            if text:
                blocks.append(text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, doc).rows:
                cells = [cell.text.strip() for cell in row.cells]
                line = " | ".join(c for c in cells if c)
                if line:
                    blocks.append(line)

    return group_blocks(blocks, display_name)


def load_pptx(path, display_name):
    """One page per slide. The slide number is the page number."""
    presentation = Presentation(path)
    pages = []

    for number, slide in enumerate(presentation.slides, start=1):
        lines = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in paragraph.runs).strip()
                    if text:
                        lines.append(text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    line = " | ".join(c for c in cells if c)
                    if line:
                        lines.append(line)
        if lines:
            pages.append(
                Document(
                    page_content="\n".join(lines),
                    metadata={"page": number, "source": display_name},
                )
            )
    return pages


# --------------------------------------------------------------------------
# OCR: reading PDF pages that are only pictures (scans)
# --------------------------------------------------------------------------
# Needs two extra packages:  pip install rapidocr-onnxruntime pypdfium2
# Without them the app works as before: scanned pages are simply skipped.
MAX_OCR_PAGES = 60          # safety limit: OCR takes a second or two per page
_ocr_engine = None


def ocr_available():
    try:
        import pypdfium2  # noqa: F401
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401
        return True
    except ImportError:
        return False


def ocr_pdf_page(path, page_number):
    """Read one PDF page (1 = first page) as a picture and return the text found, or ''."""
    global _ocr_engine
    try:
        import numpy as np
        import pypdfium2 as pdfium
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return ""
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()                      # loads the OCR models (they come with the package)
    try:
        pdf = pdfium.PdfDocument(path)
        try:
            image = pdf[page_number - 1].render(scale=2).to_pil().convert("RGB")   # 2x = sharper text
        finally:
            pdf.close()
        result, _ = _ocr_engine(np.array(image))
    except Exception as error:                        # a page OCR cannot open must not stop the upload
        print(f"page {page_number}: OCR skipped ({str(error)[:60]})")
        return ""
    if not result:
        return ""
    # each item is [box, text, confidence]; sort into reading order (top to bottom, then left to right)
    lines = sorted(result, key=lambda r: (round(r[0][0][1] / 15), r[0][0][0]))
    return "\n".join(line[1] for line in lines)
