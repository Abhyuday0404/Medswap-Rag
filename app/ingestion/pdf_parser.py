"""
pdf_parser.py
Extracts raw text from text-based medicine PDFs (leaflets, package inserts, etc.)
Uses PyMuPDF (fitz) for fast, clean text extraction.
"""

import fitz  # PyMuPDF
import os
from pathlib import Path


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from a PDF file.
    Handles multi-page PDFs — common for package inserts.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        Full extracted text as a single string.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    doc = fitz.open(str(path))
    pages_text = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")  # plain text mode
        if text.strip():
            pages_text.append(f"--- Page {page_num + 1} ---\n{text.strip()}")

    doc.close()

    if not pages_text:
        raise ValueError(f"No extractable text found in: {pdf_path}. "
                         "File may be scanned (image-based). Use OCR pipeline instead.")

    return "\n\n".join(pages_text)


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """
    Extract text from PDF bytes directly (for patient-uploaded prescriptions via FastAPI).

    Args:
        pdf_bytes: Raw bytes of the PDF file.

    Returns:
        Full extracted text as a single string.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_text = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            pages_text.append(f"--- Page {page_num + 1} ---\n{text.strip()}")

    doc.close()

    if not pages_text:
        raise ValueError("No extractable text found in uploaded PDF. "
                         "File may be a scanned image.")

    return "\n\n".join(pages_text)


def batch_extract_from_folder(folder_path: str) -> dict[str, str]:
    """
    Extract text from all PDFs in a folder.
    Used during bulk ingestion from data/raw/.

    Args:
        folder_path: Path to folder containing PDF files.

    Returns:
        Dict mapping filename -> extracted text.
        Files that fail extraction are skipped with a warning.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    results = {}
    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"[WARNING] No PDF files found in: {folder_path}")
        return results

    print(f"[INFO] Found {len(pdf_files)} PDF(s) in {folder_path}")

    for pdf_file in pdf_files:
        try:
            text = extract_text_from_pdf(str(pdf_file))
            results[pdf_file.name] = text
            print(f"[OK] Extracted: {pdf_file.name} ({len(text)} chars)")
        except Exception as e:
            print(f"[SKIP] {pdf_file.name} — {e}")

    return results


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <path_to_pdf>")
        sys.exit(1)

    text = extract_text_from_pdf(sys.argv[1])
    print(text[:2000])  # preview first 2000 chars