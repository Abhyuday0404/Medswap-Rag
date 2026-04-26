"""
models/schemas.py
Pydantic v2 models for all FastAPI request and response types.
These are the contracts between the API and any frontend / consumer.
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum


# ── Enums ─────────────────────────────────────────────────────────────────────

class IntentType(str, Enum):
    INGREDIENT_LOOKUP = "ingredient_lookup"
    FIND_SUBSTITUTE   = "find_substitute"
    SAFETY_QUESTION   = "safety_question"
    SYMPTOM_SEARCH    = "symptom_search"


class PDFTypeLabel(str, Enum):
    PRESCRIPTION = "prescription"
    LEAFLET      = "leaflet"
    UNKNOWN      = "unknown"


# ── Request models ────────────────────────────────────────────────────────────

class TextQueryRequest(BaseModel):
    """
    Patient sends a typed text query.
    At least one of text must be non-empty.
    """
    text: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Patient's question, medicine name, symptom, or any text input.",
        examples=[
            "What is in Dolo 650?",
            "Is paracetamol safe for kids?",
            "I have fever and headache, what should I take?",
            "Alternative to Crocin?",
        ],
    )

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


# ── Response models ───────────────────────────────────────────────────────────

class SubstituteInfo(BaseModel):
    """A medicine that shares the same active ingredients as the queried medicine."""
    name: str
    active_ingredients: list[str]
    dosage_forms: list[str]
    manufacturer: str
    similarity_score: float = Field(
        ge=0.0, le=1.0,
        description="Cosine similarity score from Qdrant (0-1). Higher = more similar."
    )


class MedicineAnswer(BaseModel):
    """Full answer for one medicine — structured data + LLM-generated explanation."""
    medicine_name: str
    active_ingredients: list[str]
    inactive_ingredients: list[str]
    drug_class: str
    therapeutic_use: str
    dosage_forms: list[str]
    dosage_strength: str
    contraindications: str
    answer: str = Field(
        description="LLM-generated patient-friendly explanation based on DB context."
    )
    substitutes: list[SubstituteInfo] = Field(
        default_factory=list,
        description="Medicines with same active ingredients, ranked by similarity."
    )
    found_in_db: bool = Field(
        default=True,
        description="False if medicine was not found in the database."
    )


class QueryResponse(BaseModel):
    """Top-level response returned by POST /query (text or PDF input)."""
    intent: IntentType
    medicines: list[MedicineAnswer]
    disclaimer: str = Field(
        default=(
            "This information is for general awareness only. "
            "Always consult a qualified doctor or pharmacist before switching, "
            "stopping, or starting any medication."
        )
    )
    raw_query: str = Field(description="The patient's original question, restated.")


class PDFUploadMeta(BaseModel):
    """Metadata about an uploaded PDF, returned alongside the query response."""
    filename: str
    pdf_type: PDFTypeLabel
    page_count: int
    char_count: int
    medicines_extracted: list[str] = Field(
        description="Medicine names found in the prescription."
    )


class PDFQueryResponse(BaseModel):
    """Response for PDF upload queries — wraps QueryResponse with PDF metadata."""
    pdf_meta: PDFUploadMeta
    results: QueryResponse


class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str
    qdrant_points: int
    collection: str
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    """Standardised error response body."""
    error: str
    detail: Optional[str] = None
    status_code: int