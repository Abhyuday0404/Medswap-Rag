"""
responder.py
Takes RetrievalResults and generates structured, patient-friendly answers via Groq.

One Groq call per medicine result — keeps context focused and answers accurate.
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from groq import Groq

from app.core.query_understander import ParsedQuery
from app.core.retriever import RetrievalResult
from app.core import qdrant_client as qdb


# ── Response models ───────────────────────────────────────────────────────────

@dataclass
class SubstituteInfo:
    name: str
    active_ingredients: list[str]
    dosage_forms: list[str]
    manufacturer: str
    similarity_score: float


@dataclass
class MedicineAnswer:
    medicine_name: str
    active_ingredients: list[str]
    inactive_ingredients: list[str]
    drug_class: str
    therapeutic_use: str
    dosage_forms: list[str]
    dosage_strength: str
    contraindications: str
    answer: str
    substitutes: list[SubstituteInfo] = field(default_factory=list)
    found_in_db: bool = True


@dataclass
class QueryResponse:
    intent: str
    medicines: list[MedicineAnswer]
    disclaimer: str = (
        "This information is for general awareness only. "
        "Always consult a qualified doctor or pharmacist before switching, "
        "stopping, or starting any medication."
    )
    raw_query: str = ""


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPTS = {
    "ingredient_lookup": """
You are MedSwap, a medicine information assistant for Indian patients.
The patient wants to know what is IN a medicine, or which medicines contain a specific ingredient.

Using ONLY the context provided:
- List the active ingredients clearly using bullet points
- Briefly explain what each active ingredient does in simple terms
- Mention the dosage form and strength if available
- If multiple medicines are in context, describe each one briefly in a bulleted list

Use simple language a patient can understand. Format your response beautifully using markdown lists.
Do NOT recommend or advise — only inform.
""",

    "find_substitute": """
You are MedSwap, a medicine information assistant for Indian patients.
The patient needs an alternative or substitute for a medicine.

Using ONLY the context provided:
- Confirm what the original medicine contains (active ingredients)
- List the substitute medicines that contain the same active ingredients using bullet points
- Mention that generics with the same ingredient work the same way
- Always remind the patient to consult a pharmacist or doctor before switching

Use simple language and format your response beautifully using markdown lists.
NEVER say you don't have enough information if substitutes are listed in the context.
""",

    "safety_question": """
You are MedSwap, a medicine information assistant for Indian patients.
The patient is asking about the safety of a medicine.

Using ONLY the context provided:
- Address the specific safety concern raised (age, pregnancy, condition, etc.)
- Mention relevant contraindications from the context using bullet points
- Be cautious and err on the side of recommending professional consultation
- Keep it factual — don't speculate beyond what the context says

Always recommend consulting a doctor for safety decisions. Use markdown bullet points for readability.
""",

    "symptom_search": """
You are MedSwap, a medicine information assistant for Indian patients.
The patient described symptoms and wants to know which medicines help.

Using ONLY the context provided:
- List the medicines from the context that are used for the described symptoms using clear bullet points
- Briefly explain what each medicine does next to its bullet point
- Note that a doctor or pharmacist should confirm the choice
- Do not diagnose — only provide information about medicines in the context

Format your response using beautifully formatted markdown bullet points for the medicine list. Remind the patient to consult a professional.
""",
}

DEFAULT_SYSTEM_PROMPT = """
You are MedSwap, a medicine information assistant for Indian patients.
Answer the patient's question using ONLY the context provided.
Format your answer clearly using markdown bullet points for readability.
Always recommend consulting a doctor or pharmacist for medical decisions.
"""


def _build_system_prompt(intent: str) -> str:
    return SYSTEM_PROMPTS.get(intent, DEFAULT_SYSTEM_PROMPT).strip()


def _build_user_prompt(query: ParsedQuery, result: RetrievalResult) -> str:
    """Build a focused prompt with all retrieved context."""
    context_blocks = [hit.to_context_string() for hit in result.primary_hits]
    context = "\n---\n".join(context_blocks) if context_blocks else "No matching medicine found."

    # For substitute queries, also include substitutes in context
    substitute_context = ""
    if result.substitutes:
        sub_lines = []
        for s in result.substitutes[:8]:  # max 8 substitutes in prompt
            ing = ", ".join(s.active_ingredients) if s.active_ingredients else "unknown"
            sub_lines.append(f"- {s.medicine_name} (contains: {ing}, form: {', '.join(s.dosage_forms) or 'unknown'})")
        substitute_context = "\n\nAvailable substitutes with same active ingredients:\n" + "\n".join(sub_lines)

    return (
        f"Patient's question: {query.original_question}\n\n"
        f"Medicine/ingredient being asked about: {result.medicine_name}\n\n"
        f"Context from database:\n{context}"
        f"{substitute_context}\n\n"
        f"Answer the patient's question based on the context above. "
        f"If substitutes are listed, mention them by name."
    )


# ── Groq client ───────────────────────────────────────────────────────────────

def _get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set.")
    return Groq(api_key=api_key)


# ── Answer generation ─────────────────────────────────────────────────────────

def _generate_answer(
    query: ParsedQuery,
    result: RetrievalResult,
    client: Groq,
    model: str,
) -> str:
    """Generate a patient-facing answer for one medicine result."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _build_system_prompt(query.intent)},
                {"role": "user",   "content": _build_user_prompt(query, result)},
            ],
            temperature=0.2,
            max_tokens=600,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Unable to generate answer at this time. Please try again. ({type(e).__name__})"


def _build_substitute_list(substitutes: list[qdb.SearchResult]) -> list[SubstituteInfo]:
    return [
        SubstituteInfo(
            name=s.medicine_name,
            active_ingredients=s.active_ingredients,
            dosage_forms=s.dosage_forms,
            manufacturer=s.manufacturer,
            similarity_score=s.score,
        )
        for s in substitutes
    ]


def _result_to_medicine_answer(
    query: ParsedQuery,
    result: RetrievalResult,
    client: Groq,
    model: str,
) -> MedicineAnswer:
    """Convert one RetrievalResult into a MedicineAnswer."""

    # No results in DB
    if not result.has_results():
        return MedicineAnswer(
            medicine_name=result.medicine_name,
            active_ingredients=[],
            inactive_ingredients=[],
            drug_class="",
            therapeutic_use="",
            dosage_forms=[],
            dosage_strength="",
            contraindications="",
            answer=(
                f"Sorry, we couldn't find '{result.medicine_name}' in our database. "
                "Please consult a pharmacist or check the medicine packaging directly."
            ),
            substitutes=[],
            found_in_db=False,
        )

    best = result.best_hit()
    answer_text = _generate_answer(query, result, client, model)

    return MedicineAnswer(
        medicine_name=best.medicine_name,
        active_ingredients=best.active_ingredients,
        inactive_ingredients=best.inactive_ingredients,
        drug_class=best.drug_class,
        therapeutic_use=best.therapeutic_use,
        dosage_forms=best.dosage_forms,
        dosage_strength=best.dosage_strength,
        contraindications=best.contraindications,
        answer=answer_text,
        substitutes=_build_substitute_list(result.substitutes),
        found_in_db=True,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def generate_response(
    query: ParsedQuery,
    results: list[RetrievalResult],
    model: str = "llama-3.3-70b-versatile",
    client: Groq | None = None,
) -> QueryResponse:
    """
    Generate the final QueryResponse from ParsedQuery + retrieval results.
    One Groq call per medicine result.
    """
    if client is None:
        client = _get_groq_client()

    medicine_answers = [
        _result_to_medicine_answer(query, result, client, model)
        for result in results
    ]

    return QueryResponse(
        intent=query.intent,
        medicines=medicine_answers,
        raw_query=query.original_question,
    )


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    from app.core.query_understander import understand_query
    from app.core.retriever import retrieve

    tests = [
        "I dont have dolo 650 at home what are the alternatives",
        "What medicines contain paracetamol?",
        "Is ibuprofen safe for kids?",
        "something for fever and cold",
    ]

    for text in tests:
        print(f"\n{'='*60}")
        print(f"Query: {text}")
        query   = understand_query(text)
        results = retrieve(query)
        resp    = generate_response(query, results)
        print(f"Intent: {resp.intent}")
        for med in resp.medicines:
            print(f"Medicine : {med.medicine_name}")
            print(f"Active   : {med.active_ingredients}")
            print(f"Answer   : {med.answer[:200]}...")
            print(f"Subs     : {[s.name for s in med.substitutes[:3]]}")
        print(f"Disclaimer: {resp.disclaimer}")