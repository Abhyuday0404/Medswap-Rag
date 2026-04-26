"""
query_understander.py
Takes raw patient input and classifies intent + extracts structured entities.

Designed for real-world patient language — messy, informal, regional phrasing.
Falls back deterministically when the LLM misses extractions.

Supported intents:
  - ingredient_lookup  → "what's in Dolo 650?" / "medicines with paracetamol"
  - find_substitute    → "alternative to Crocin?" / "cheaper option for Augmentin"
  - safety_question    → "is ibuprofen safe for kids?" / "can I take this during pregnancy?"
  - symptom_search     → "something for fever" / "my head is hurting badly"
"""

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from groq import Groq


# ── Output schema ─────────────────────────────────────────────────────────────

VALID_INTENTS = {
    "ingredient_lookup",
    "find_substitute",
    "safety_question",
    "symptom_search",
}


@dataclass
class ParsedQuery:
    intent: str
    medicines_mentioned: list[str] = field(default_factory=list)
    active_ingredients_mentioned: list[str] = field(default_factory=list)
    symptoms_mentioned: list[str] = field(default_factory=list)
    original_question: str = ""

    def primary_medicine(self) -> str | None:
        return self.medicines_mentioned[0] if self.medicines_mentioned else None

    def has_medicine(self) -> bool:
        return bool(self.medicines_mentioned)

    def has_symptoms(self) -> bool:
        return bool(self.symptoms_mentioned)


# ── System prompt ─────────────────────────────────────────────────────────────

UNDERSTAND_SYSTEM_PROMPT = """
You are a medical query parser for an Indian medicine information app.
Patients speak in English, Hinglish, or informal language. Be generous in extraction.

Classify intent as exactly one of:
- "ingredient_lookup"  → patient asks what is IN a medicine, OR asks which medicines CONTAIN an ingredient
- "find_substitute"    → patient wants an alternative, generic, cheaper, or equivalent medicine
- "safety_question"    → patient asks if a medicine is safe for a condition, age group, pregnancy, etc.
- "symptom_search"     → patient describes symptoms or a condition and wants a medicine recommendation

Return ONLY valid JSON. No markdown, no explanation, no extra text.

{
  "intent": "<one of the four intents>",
  "medicines_mentioned": ["brand or medicine names like Dolo, Crocin, Augmentin 625"],
  "active_ingredients_mentioned": ["generic/chemical names like paracetamol, ibuprofen, amoxicillin"],
  "symptoms_mentioned": ["symptoms or conditions like fever, headache, diabetes, cold"],
  "original_question": "patient question restated clearly in one sentence"
}

Critical rules:
- "medicines with paracetamol" → intent=ingredient_lookup, active_ingredients_mentioned=["paracetamol"]
- "what contains ibuprofen" → intent=ingredient_lookup, active_ingredients_mentioned=["ibuprofen"]
- "substitute for Crocin" → intent=find_substitute, medicines_mentioned=["Crocin"]
- "is paracetamol safe for kids" → intent=safety_question, active_ingredients_mentioned=["paracetamol"]
- "something for fever" → intent=symptom_search, symptoms_mentioned=["fever"]
- "Dolo 650 side effects" → intent=safety_question, medicines_mentioned=["Dolo 650"]
- "what is in Augmentin" → intent=ingredient_lookup, medicines_mentioned=["Augmentin"]
- Brand names (Crocin, Dolo, Combiflam, Augmentin) go in medicines_mentioned
- Generic/chemical names (paracetamol, amoxicillin, ibuprofen) go in active_ingredients_mentioned
- If nothing fits a field, use []
- Keep symptoms lowercase
"""


# ── Known common ingredients for deterministic fallback ──────────────────────
# Covers the most common active ingredients in Indian medicines.
# Used when the LLM correctly classifies intent but misses the extraction.

KNOWN_INGREDIENTS = {
    "paracetamol", "acetaminophen", "ibuprofen", "aspirin", "diclofenac",
    "amoxicillin", "amoxycillin", "azithromycin", "ciprofloxacin", "metformin",
    "atorvastatin", "amlodipine", "omeprazole", "pantoprazole", "ranitidine",
    "cetirizine", "levocetirizine", "fexofenadine", "montelukast", "salbutamol",
    "prednisolone", "dexamethasone", "metronidazole", "fluconazole", "clotrimazole",
    "clopidogrel", "atenolol", "metoprolol", "ramipril", "losartan", "telmisartan",
    "rosuvastatin", "simvastatin", "glimepiride", "insulin", "levothyroxine",
    "alprazolam", "clonazepam", "diazepam", "sertraline", "escitalopram",
    "aceclofenac", "nimesulide", "ketorolac", "tramadol", "codeine",
    "cefixime", "ceftriaxone", "doxycycline", "erythromycin", "levofloxacin",
    "pregabalin", "gabapentin", "amitriptyline", "chlorpheniramine", "domperidone",
    "ondansetron", "ranitidine", "famotidine", "lactulose", "bisacodyl",
    "hydroxychloroquine", "ivermectin", "albendazole", "mebendazole",
    "calcium", "vitamin", "zinc", "iron", "folic acid", "b12", "d3",
    "sildenafil", "tadalafil", "dutasteride", "finasteride", "tamsulosin",
}

# Common brand → generic mappings for deterministic medicine name normalisation
BRAND_TO_GENERIC = {
    "dolo": "paracetamol",
    "crocin": "paracetamol",
    "calpol": "paracetamol",
    "tylenol": "paracetamol",
    "combiflam": "ibuprofen paracetamol",
    "brufen": "ibuprofen",
    "advil": "ibuprofen",
    "disprin": "aspirin",
    "ecosprin": "aspirin",
    "augmentin": "amoxicillin clavulanic acid",
    "azithral": "azithromycin",
    "zithromax": "azithromycin",
    "ciplox": "ciprofloxacin",
    "glucophage": "metformin",
    "glycomet": "metformin",
    "lipitor": "atorvastatin",
    "amlip": "amlodipine",
    "omez": "omeprazole",
    "pantop": "pantoprazole",
    "pan": "pantoprazole",
    "rantac": "ranitidine",
    "cetiriz": "cetirizine",
    "allegra": "fexofenadine",
    "asthalin": "salbutamol",
    "betnesol": "betamethasone",
    "atarax": "hydroxyzine",
}


# ── Groq client ───────────────────────────────────────────────────────────────

def _get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set.")
    return Groq(api_key=api_key)


def _safe_json(content: str) -> dict:
    """Strip markdown fences and parse JSON safely."""
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    return json.loads(content)


# ── Deterministic fallbacks ───────────────────────────────────────────────────

def _extract_ingredients_deterministic(text: str) -> list[str]:
    """
    Scan query text for known ingredient names.
    Returns a list of matched ingredient names (lowercase).
    Used when LLM correctly classifies intent but misses extraction.
    """
    t = text.lower()
    found = []

    # Direct pattern matches
    patterns = [
        r"(?:contain|contains|containing|with|having)\s+(?:the\s+)?(?:active\s+)?ingredient\s+([a-z][a-z\s\-]{2,30}?)(?:\s*\?|$|\s+in\b|\s+medicines|\s+tablet|\s+syrup)",
        r"(?:active\s+)?ingredient\s*[:\-]?\s*([a-z][a-z\-]{2,30})",
        r"medicines?\s+(?:with|having|containing)\s+([a-z][a-z\s\-]{2,30}?)(?:\s*\?|$|\s+in\b)",
        r"which\s+medicines?\s+(?:have|has|contain)\s+([a-z][a-z\s\-]{2,30}?)(?:\s*\?|$)",
        r"list\s+(?:of\s+)?medicines?\s+(?:with|containing)\s+([a-z][a-z\s\-]{2,30}?)(?:\s*\?|$)",
    ]

    for pattern in patterns:
        m = re.search(pattern, t)
        if m:
            candidate = m.group(1).strip().rstrip("?").strip()
            if candidate and len(candidate) > 2:
                found.append(candidate)

    # Also scan for any known ingredient appearing directly in the text
    for ingredient in KNOWN_INGREDIENTS:
        if ingredient in t and ingredient not in found:
            found.append(ingredient)

    return list(dict.fromkeys(found))  # deduplicate preserving order


def _extract_medicines_deterministic(text: str) -> list[str]:
    """
    Scan for brand names using the known brand→generic map.
    Returns brand names found in the text.
    """
    t = text.lower()
    found = []
    for brand in BRAND_TO_GENERIC:
        # Match whole word
        if re.search(r'\b' + re.escape(brand) + r'\b', t):
            # Return the original casing from text if possible
            m = re.search(re.escape(brand), t, re.IGNORECASE)
            if m:
                found.append(m.group(0))
    return found


def _classify_intent_deterministic(text: str) -> str | None:
    """
    Rule-based intent classification as a pre-check or fallback.
    Returns intent string or None if cannot determine.
    """
    t = text.lower()

    substitute_patterns = [
        r"\b(substitute|alternative|replace|instead of|generic|cheaper|equivalent|swap)\b",
        r"\binstead\b.*\bof\b",
        r"\bchange\b.*\bmedicine\b",
    ]
    if any(re.search(p, t) for p in substitute_patterns):
        return "find_substitute"

    safety_patterns = [
        r"\b(safe|safety|danger|harmful|side effect|overdose|allerg|react|interact|avoid|warning|precaution)\b",
        r"\b(can i|should i|is it ok|is it safe)\b",
        r"\b(pregnant|pregnancy|breastfeed|child|kid|baby|infant|elder|senior|diabetic|hypertens)\b",
    ]
    if any(re.search(p, t) for p in safety_patterns):
        return "safety_question"

    ingredient_patterns = [
        r"\b(contain|contains|containing|ingredient|composition|what is in|what's in|made of|composed of)\b",
        r"\bmedicines?\s+(with|having|for)\b",
        r"\blist\s+(of\s+)?medicines?\b",
        r"\bwhich\s+medicines?\b",
    ]
    if any(re.search(p, t) for p in ingredient_patterns):
        return "ingredient_lookup"

    symptom_patterns = [
        r"\b(fever|cold|cough|pain|headache|ache|nausea|vomit|diarrhea|diarrhoea|constipat|acidity|gas|bloat|infection|allerg|rash|itch|swelling|diabetes|bp|blood pressure|cholesterol|anxiety|depression|sleep|insomnia)\b",
        r"\b(something for|medicine for|tablet for|syrup for|what (should|can) i take)\b",
        r"\bi (have|am having|am suffering|feel)\b",
    ]
    if any(re.search(p, t) for p in symptom_patterns):
        return "symptom_search"

    return None


# ── Public API ────────────────────────────────────────────────────────────────

def understand_query(
    text: str,
    model: str = "llama-3.3-70b-versatile",
    client: Groq | None = None,
) -> ParsedQuery:
    """
    Parse a patient's text input into a structured ParsedQuery.
    Uses Groq LLM as primary parser with deterministic fallbacks for robustness.
    """
    if not text or not text.strip():
        raise ValueError("Input text is empty.")

    if client is None:
        client = _get_groq_client()

    # ── LLM parse ─────────────────────────────────────────────────────────────
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": UNDERSTAND_SYSTEM_PROMPT},
            {"role": "user", "content": text.strip()},
        ],
        temperature=0.0,
        max_tokens=512,
    )

    raw = response.choices[0].message.content
    try:
        parsed = _safe_json(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Query understander returned invalid JSON: {e}\nRaw: {raw}")

    intent = parsed.get("intent", "")
    if intent not in VALID_INTENTS:
        # LLM returned bad intent — use deterministic fallback
        intent = _classify_intent_deterministic(text) or "symptom_search"

    medicines    = [m for m in (parsed.get("medicines_mentioned") or []) if m]
    ingredients  = [i.lower() for i in (parsed.get("active_ingredients_mentioned") or []) if i]
    symptoms     = [s.lower() for s in (parsed.get("symptoms_mentioned") or []) if s]
    original_q   = parsed.get("original_question", text.strip()) or text.strip()

    # ── Deterministic fallbacks ────────────────────────────────────────────────

    # If no medicines found, scan known brands
    if not medicines:
        det_medicines = _extract_medicines_deterministic(text)
        if det_medicines:
            medicines = det_medicines

    # If ingredient_lookup with no ingredients and no medicines — extract deterministically
    if intent == "ingredient_lookup" and not ingredients and not medicines:
        det_ingredients = _extract_ingredients_deterministic(text)
        if det_ingredients:
            ingredients = det_ingredients

    # If ingredient_lookup with ingredients but LLM also set medicines — keep both
    # If intent is ingredient_lookup but we only got a medicine name, that's fine —
    # retriever will do exact name lookup

    # If symptom_search with no symptoms — use full text as fallback
    if intent == "symptom_search" and not symptoms:
        symptoms = [text.lower().strip()]

    # Edge case: query mentions both a brand and "substitute" → force find_substitute
    t_lower = text.lower()
    if medicines and re.search(r"\b(substitute|alternative|cheaper|replace|generic)\b", t_lower):
        intent = "find_substitute"

    return ParsedQuery(
        intent=intent,
        medicines_mentioned=medicines,
        active_ingredients_mentioned=ingredients,
        symptoms_mentioned=symptoms,
        original_question=original_q,
    )


def extract_medicines_from_prescription(
    prescription_text: str,
    model: str = "llama-3.3-70b-versatile",
    client: Groq | None = None,
) -> list[dict[str, str]]:
    """Extract all medicines mentioned in a prescription PDF text."""
    if client is None:
        client = _get_groq_client()

    PRESCRIPTION_PROMPT = """
You are a prescription reader. Extract all medicine names and dosages from a prescription or medical document.
Return ONLY valid JSON. No markdown, no explanation.

{
  "medicines": [
    { "name": "Medicine name", "dosage": "dosage if mentioned, else empty string" }
  ]
}

Rules:
- Include brand names as written on the prescription.
- If you cannot find any medicines, return { "medicines": [] }.
- Do not hallucinate medicines not present in the text.
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PRESCRIPTION_PROMPT},
            {"role": "user", "content": f"Extract medicines from this prescription:\n\n{prescription_text[:4000]}"},
        ],
        temperature=0.0,
        max_tokens=512,
    )

    raw = response.choices[0].message.content
    try:
        parsed = _safe_json(raw)
        return parsed.get("medicines", [])
    except json.JSONDecodeError:
        return []


def prescription_to_queries(
    prescription_text: str,
    model: str = "llama-3.3-70b-versatile",
    client: Groq | None = None,
) -> list[ParsedQuery]:
    """Convert a prescription PDF text into one ParsedQuery per medicine found."""
    if client is None:
        client = _get_groq_client()

    medicines = extract_medicines_from_prescription(prescription_text, model, client)
    queries = []

    for med in medicines:
        name   = med.get("name", "").strip()
        dosage = med.get("dosage", "").strip()
        if not name:
            continue

        question = f"What is in {name}"
        if dosage:
            question += f" {dosage}"
        question += "? And are there any substitutes?"

        queries.append(ParsedQuery(
            intent="ingredient_lookup",
            medicines_mentioned=[name],
            active_ingredients_mentioned=[],
            symptoms_mentioned=[],
            original_question=question,
        ))

    return queries


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    test_cases = [
        "What medicines contain the active ingredient paracetamol?",
        "What is in Dolo 650?",
        "I need an alternative to Crocin, it's too expensive",
        "Is ibuprofen safe for a 5 year old child?",
        "I have fever and body ache, what medicine should I take?",
        "which medicines have amoxicillin?",
        "Dolo 650 side effects",
        "mujhe bukhaar hai kya lena chahiye",   # Hinglish
        "something for my headache please",
        "can a diabetic take ibuprofen?",
        "cheaper alternative to Augmentin 625",
    ]

    for query in test_cases:
        result = understand_query(query)
        print(f"\nQuery  : {query}")
        print(f"Intent : {result.intent}")
        print(f"Meds   : {result.medicines_mentioned}")
        print(f"Ingred : {result.active_ingredients_mentioned}")
        print(f"Sympts : {result.symptoms_mentioned}")