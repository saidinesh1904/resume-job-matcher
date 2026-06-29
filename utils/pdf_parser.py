from pathlib import Path

import pdfplumber
from PyPDF2 import PdfReader

from utils.logger import get_logger

logger = get_logger(__name__)


def extract_text_pypdf2(pdf_path: str) -> str:
    pdf_path=Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    text_parts=[  ]
    reader=PdfReader(str(pdf_path))
    for page in reader.pages:
        page_text=page.extract_text() or ""
        text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_pdfplumber(pdf_path: str) -> str:
    pdf_path=Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found : {pdf_path}")
    text_parts=[  ]
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text=page.extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_resume_text(pdf_path: str, extractor: str="pdfplumber") -> str:
    if extractor == "pdfplumber":
        primary = extract_text_pdfplumber
        fallback = extract_text_pypdf2
    else:
        primary = extract_text_pypdf2
        fallback = extract_text_pdfplumber
    text = primary(pdf_path).strip()
    if not text:
        logger.warning(f"{extractor} returned no text for {pdf_path}; trying fallback extractor")
        text=fallback(pdf_path).strip()
    if not text:
        logger.warning(
            f"No extractable text found in {pdf_path}. "
            "the pdf may be scanned— OCR is required."
        )
    return text


