"""
core/pdf_extractor.py
Handles patient-uploaded PDF files at QUERY TIME.
This is different from ingestion/pdf_parser.py which processes your medicine database.

Responsibilities:
  - Accept raw PDF bytes from FastAPI (UploadFile)
  - Extract clean text from text-based PDFs
  - Detect if the PDF looks like a prescription vs a medicine leaflet
  - Return structured output ready for query_understander.prescription_to_queries()

The distinction between prescription and leaflet matters:
  - Prescription → extract medicine list → run ingredient_lookup + find_substitute per medicine
  - Leaflet      → treat as a single medicine query → run ingredient_lookup
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from enum import Enum

import fitz  # PyMuPDF


# ── PDF type detection ────────────────────────────────────────────────────────

class PDFType(str, Enum):
    PRESCRIPTION = "prescription"   # doctor-written, lists multiple medicines
    LEAFLET      = "leaflet"        # package insert / product info for one medicine
    UNKNOWN      = "unknown"        # can't determine — treat as prescription (safer)


# Heuristic keyword sets for type detection
_PRESCRIPTION_SIGNALS = {
    "rx", "prescription", "prescribed by", "dr.", "doctor", "clinic",
    "patient name", "date of birth", "diagnosis", "sig:", "dispense",
    "refill", "pharmacy", "tablet", "capsule", "twice daily", "once daily",
    "bd", "od", "tds", "sos", "prn", "mg", "ml",
}

_LEAFLET_SIGNALS = {
    "package insert", "product information", "prescribing information",
    "summary of product characteristics", "smpc", "composition",
    "pharmacokinetics", "pharmacodynamics", "clinical trials",
    "adverse reactions", "contraindications", "storage conditions",
    "manufactured by", "marketed by", "batch no", "mfg date", "exp date",
}


def _detect_pdf_type(text: str) -> PDFType:
    """
    Heuristically determine if a PDF is a prescription or a medicine leaflet.
    Based on keyword frequency in the first 1500 characters.
    """
    sample = text[:1500].lower()
    words = set(re.findall(r"[a-z.]+", sample))

    prescription_score = len(words & _PRESCRIPTION_SIGNALS)
    leaflet_score = len(words & _LEAFLET_SIGNALS)

    if leaflet_score > prescription_score and leaflet_score >= 3:
        return PDFType.LEAFLET
    if prescription_score >= 2:
        return PDFType.PRESCRIPTION
    return PDFType.UNKNOWN


# ── Extraction result ─────────────────────────────────────────────────────────

@dataclass
class ExtractedPDF:
    raw_text: str           # full extracted text
    pdf_type: PDFType       # prescription | leaflet | unknown
    page_count: int
    char_count: int
    filename: str = ""

    def is_empty(self) -> bool:
        return not self.raw_text.strip()

    def preview(self, chars: int = 300) -> str:
        return self.raw_text[:chars]


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_from_bytes(
    pdf_bytes: bytes,
    filename: str = "upload.pdf",
) -> ExtractedPDF:
    """
    Extract text from a patient-uploaded PDF (received as raw bytes from FastAPI).

    Args:
        pdf_bytes: Raw bytes of the uploaded PDF.
        filename: Original filename for logging/context.

    Returns:
        ExtractedPDF with text, type, and metadata.

    Raises:
        ValueError: If PDF has no extractable text (likely scanned).
        RuntimeError: If PyMuPDF fails to open the file.
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF '{filename}': {e}")

    page_count = len(doc)
    pages_text = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        cleaned = _clean_page_text(text)
        if cleaned:
            pages_text.append(cleaned)

    doc.close()

    full_text = "\n\n".join(pages_text).strip()

    if not full_text:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "The PDF may be a scanned image. Please upload a text-based PDF "
            "or type your medicine name directly."
        )

    pdf_type = _detect_pdf_type(full_text)

    return ExtractedPDF(
        raw_text=full_text,
        pdf_type=pdf_type,
        page_count=page_count,
        char_count=len(full_text),
        filename=filename,
    )


def extract_from_path(file_path: str) -> ExtractedPDF:
    """
    Extract text from a PDF file on disk.
    Thin wrapper around extract_from_bytes for local file testing.

    Args:
        file_path: Absolute or relative path to PDF.

    Returns:
        ExtractedPDF with text and metadata.
    """
    from pathlib import Path
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    with open(str(path), "rb") as f:
        pdf_bytes = f.read()

    return extract_from_bytes(pdf_bytes, filename=path.name)


# ── Text cleaning ─────────────────────────────────────────────────────────────

def _clean_page_text(raw: str) -> str:
    """
    Clean a single page's extracted text.
    PyMuPDF sometimes produces garbled whitespace, ligatures, or header artifacts.
    """
    if not raw:
        return ""

    # Normalise unicode ligatures (fi, fl, ff common in PDFs)
    ligatures = {
        "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
        "\ufb03": "ffi", "\ufb04": "ffl",
    }
    for lig, replacement in ligatures.items():
        raw = raw.replace(lig, replacement)

    # Collapse excessive whitespace but preserve paragraph breaks
    lines = raw.splitlines()
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# ── Segmentation helpers ──────────────────────────────────────────────────────

def split_into_sections(text: str) -> dict[str, str]:
    """
    Attempt to split a medicine leaflet into labelled sections.
    Useful for targeted extraction (e.g. only contraindications).

    Common section headers in Indian medicine leaflets:
    Composition, Uses, Dosage, Side Effects, Contraindications,
    Storage, Manufactured By, etc.

    Args:
        text: Full extracted text from a leaflet PDF.

    Returns:
        Dict mapping section name → section text.
        If no sections detected, returns {"full": text}.
    """
    section_pattern = re.compile(
        r"^(?P<header>[A-Z][A-Z\s\/]{3,50}):?\s*$",
        re.MULTILINE,
    )

    matches = list(section_pattern.finditer(text))
    if len(matches) < 2:
        return {"full": text}

    sections = {}
    for i, match in enumerate(matches):
        header = match.group("header").strip().lower()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[header] = text[start:end].strip()

    return sections


def get_relevant_section(text: str, intent: str) -> str:
    """
    Return the most relevant section of a leaflet for a given query intent.
    Falls back to the full text if sections can't be detected.

    Args:
        text: Full leaflet text.
        intent: One of ingredient_lookup | find_substitute | safety_question | symptom_search

    Returns:
        Most relevant section text, or full text.
    """
    INTENT_SECTION_MAP = {
        "ingredient_lookup": ["composition", "ingredients", "active ingredients"],
        "safety_question":   ["contraindications", "warnings", "precautions", "side effects"],
        "symptom_search":    ["uses", "indications", "therapeutic use"],
        "find_substitute":   ["composition", "ingredients"],
    }

    sections = split_into_sections(text)
    if "full" in sections:
        return text  # couldn't segment

    target_headers = INTENT_SECTION_MAP.get(intent, [])
    for target in target_headers:
        for key in sections:
            if target in key:
                return sections[key]

    return text  # fallback to full text


# ── FastAPI integration helper ────────────────────────────────────────────────

async def extract_from_upload(upload_file) -> ExtractedPDF:
    """
    Async helper for FastAPI UploadFile objects.

    Usage in router:
        from fastapi import UploadFile
        extracted = await extract_from_upload(file)

    Args:
        upload_file: FastAPI UploadFile instance.

    Returns:
        ExtractedPDF ready for query_understander.
    """
    pdf_bytes = await upload_file.read()
    filename = upload_file.filename or "upload.pdf"

    if not filename.lower().endswith(".pdf"):
        raise ValueError(f"Expected a PDF file, got: {filename}")

    return extract_from_bytes(pdf_bytes, filename=filename)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python pdf_extractor.py <path_to_pdf>")
        sys.exit(1)

    result = extract_from_path(sys.argv[1])
    print(f"Filename  : {result.filename}")
    print(f"PDF Type  : {result.pdf_type}")
    print(f"Pages     : {result.page_count}")
    print(f"Chars     : {result.char_count}")
    print(f"\nPreview:\n{result.preview(500)}")

    sections = split_into_sections(result.raw_text)
    if "full" not in sections:
        print(f"\nDetected sections: {list(sections.keys())}")