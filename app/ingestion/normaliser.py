"""
normaliser.py
Takes raw input (extracted PDF text or raw dict from CSV/JSON) and enforces
the unified MedSwap medicine schema using a Groq LLM call.

This is a ONE-TIME operation per medicine at ingestion time — not at query time.
The output is a clean MedicineRecord ready to be upserted into Qdrant.
"""

import json
import os
import re
from groq import Groq
from dataclasses import dataclass, field, asdict


# ── Target schema ─────────────────────────────────────────────────────────────

@dataclass
class MedicineRecord:
    medicine_name: str
    brand_names: list[str] = field(default_factory=list)
    active_ingredients: list[str] = field(default_factory=list)
    inactive_ingredients: list[str] = field(default_factory=list)
    drug_class: str = ""
    therapeutic_use: str = ""
    dosage_forms: list[str] = field(default_factory=list)
    dosage_strength: str = ""
    contraindications: str = ""
    manufacturer: str = ""
    source_file: str = ""
    source_type: str = ""   # "pdf" | "csv" | "json"
    raw_text: str = ""      # kept for semantic vector embedding

    def to_dict(self) -> dict:
        return asdict(self)

    def ingredient_embedding_text(self) -> str:
        """Text used for ingredient-based similarity vector."""
        parts = self.active_ingredients + [self.medicine_name]
        return ", ".join(parts).lower()

    def semantic_embedding_text(self) -> str:
        """Text used for semantic search vector (patient questions)."""
        return (
            f"Medicine: {self.medicine_name}. "
            f"Active ingredients: {', '.join(self.active_ingredients)}. "
            f"Used for: {self.therapeutic_use}. "
            f"Drug class: {self.drug_class}. "
            f"{self.raw_text[:1000]}"  # cap raw text to avoid token bloat
        )

    def is_valid(self) -> bool:
        """A record is valid if it has at least a name and one active ingredient."""
        return bool(self.medicine_name.strip()) and bool(self.active_ingredients)


# ── Groq normaliser ───────────────────────────────────────────────────────────

NORMALISE_SYSTEM_PROMPT = """
You are a medical data extraction assistant. Your job is to extract structured medicine information from raw text.

Return ONLY a valid JSON object with exactly these fields. No extra text, no markdown fences.

{
  "medicine_name": "Primary name of the medicine (string)",
  "brand_names": ["list", "of", "brand", "names"],
  "active_ingredients": ["list", "of", "active", "ingredients"],
  "inactive_ingredients": ["list", "of", "excipients", "or", "inactive", "ingredients"],
  "drug_class": "Pharmacological class (string)",
  "therapeutic_use": "What conditions or symptoms this treats (string)",
  "dosage_forms": ["tablet", "syrup", "injection"],
  "dosage_strength": "e.g. 500mg, 10mg/5ml (string)",
  "contraindications": "Who should not use this medicine (string)",
  "manufacturer": "Company name (string)"
}

Rules:
- If a field is not found in the text, use "" for strings and [] for lists.
- active_ingredients must be generic chemical names (e.g. paracetamol, not Crocin).
- Keep ingredient names lowercase.
- therapeutic_use should be a clear human-readable sentence.
- Never guess or hallucinate. Only extract what is clearly present in the text.
"""


def _call_groq_normalise(raw_text: str, client: Groq, model: str) -> dict:
    """
    Call Groq to extract structured fields from raw medicine text.
    Returns a dict matching MedicineRecord fields.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": NORMALISE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract medicine information from this text:\n\n{raw_text[:4000]}"}
        ],
        temperature=0.0,  # deterministic extraction
        max_tokens=1000,
    )

    content = response.choices[0].message.content.strip()

    # Strip markdown fences if model adds them despite instructions
    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    return json.loads(content)


def normalise_from_text(
    raw_text: str,
    source_file: str = "",
    source_type: str = "pdf",
    client: Groq = None,
    model: str = "llama-3.3-70b-versatile",
) -> MedicineRecord | None:
    """
    Normalise a raw text string (from PDF extraction) into a MedicineRecord.

    Args:
        raw_text: Full extracted text from PDF.
        source_file: Original filename for traceability.
        source_type: "pdf"
        client: Groq client instance.
        model: Groq model to use.

    Returns:
        MedicineRecord or None if extraction fails.
    """
    if client is None:
        client = Groq(api_key=os.environ["GROQ_API_KEY"])

    try:
        extracted = _call_groq_normalise(raw_text, client, model)
        record = MedicineRecord(
            medicine_name=extracted.get("medicine_name", ""),
            brand_names=extracted.get("brand_names", []),
            active_ingredients=extracted.get("active_ingredients", []),
            inactive_ingredients=extracted.get("inactive_ingredients", []),
            drug_class=extracted.get("drug_class", ""),
            therapeutic_use=extracted.get("therapeutic_use", ""),
            dosage_forms=extracted.get("dosage_forms", []),
            dosage_strength=extracted.get("dosage_strength", ""),
            contraindications=extracted.get("contraindications", ""),
            manufacturer=extracted.get("manufacturer", ""),
            source_file=source_file,
            source_type=source_type,
            raw_text=raw_text[:3000],  # store truncated for payload
        )
        return record if record.is_valid() else None

    except (json.JSONDecodeError, KeyError) as e:
        print(f"[ERROR] Normalisation failed for {source_file}: {e}")
        return None


def normalise_from_raw_dict(
    raw_dict: dict,
    client: Groq = None,
    model: str = "llama-3.3-70b-versatile",
) -> MedicineRecord | None:
    """
    Normalise a raw dict (from CSV/JSON parser) into a MedicineRecord.
    First tries direct field mapping; uses Groq only if critical fields are missing.

    Args:
        raw_dict: Output from csv_json_parser (already partially mapped).
        client: Groq client instance.
        model: Groq model to use.

    Returns:
        MedicineRecord or None if extraction fails.
    """
    def clean_list(val) -> list[str]:
        if isinstance(val, list):
            return [str(v).strip().lower() for v in val if str(v).strip()]
        if isinstance(val, str) and val.strip():
            return [v.strip().lower() for v in val.split(",") if v.strip()]
        return []

    def clean_str(val) -> str:
        if val and str(val).strip() not in ("", "nan", "None"):
            return str(val).strip()
        return ""

    # ── Try direct mapping first ──────────────────────────────────────────────
    name = clean_str(raw_dict.get("medicine_name"))
    active = clean_list(raw_dict.get("active_ingredients"))

    # If we have a name and ingredients, build the record directly (no Groq call needed)
    if name and active:
        return MedicineRecord(
            medicine_name=name,
            brand_names=clean_list(raw_dict.get("brand_names")),
            active_ingredients=active,
            inactive_ingredients=clean_list(raw_dict.get("inactive_ingredients")),
            drug_class=clean_str(raw_dict.get("drug_class")),
            therapeutic_use=clean_str(raw_dict.get("therapeutic_use")),
            dosage_forms=clean_list(raw_dict.get("dosage_forms")),
            dosage_strength=clean_str(raw_dict.get("dosage_strength")),
            contraindications=clean_str(raw_dict.get("contraindications")),
            manufacturer=clean_str(raw_dict.get("manufacturer")),
            source_file=raw_dict.get("source_file", ""),
            source_type=raw_dict.get("source_type", "csv"),
            raw_text=raw_dict.get("raw_text", ""),
        )

    # ── Fall back to Groq if critical fields missing ──────────────────────────
    print(f"[INFO] Falling back to Groq for: {name or 'unknown'} (missing active ingredients)")
    raw_text = raw_dict.get("raw_text", "")
    if not raw_text:
        print(f"[SKIP] No raw_text available for Groq fallback.")
        return None

    if client is None:
        client = Groq(api_key=os.environ["GROQ_API_KEY"])

    return normalise_from_text(
        raw_text=raw_text,
        source_file=raw_dict.get("source_file", ""),
        source_type=raw_dict.get("source_type", "csv"),
        client=client,
        model=model,
    )


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv
    load_dotenv()

    sample_text = """
    Dolo 650 Tablet
    Composition: Paracetamol 650mg
    Manufacturer: Micro Labs Ltd.
    Therapeutic Use: Relief of mild to moderate pain and fever.
    Drug Class: Analgesic, Antipyretic
    Dosage Form: Tablet
    Inactive Ingredients: Starch, Magnesium Stearate, Microcrystalline Cellulose
    Contraindications: Avoid in patients with liver disease or known hypersensitivity to paracetamol.
    """

    record = normalise_from_text(raw_text=sample_text, source_file="test.pdf")
    if record:
        import pprint
        pprint.pprint(record.to_dict())
    else:
        print("Normalisation returned None")