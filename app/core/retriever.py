"""
retriever.py
Routes a ParsedQuery to the correct Qdrant search strategy.

Intent → strategy mapping:
  ingredient_lookup → fetch by name OR filter by ingredient → semantic fallback
  find_substitute   → fetch source medicine → ingredient vector similarity
  safety_question   → semantic search with full context
  symptom_search    → semantic search on symptom description

All strategies include fallbacks so empty results are minimised.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from app.core.embedder import semantic_embed, ingredient_embed
from app.core.query_understander import ParsedQuery
from app.core import qdrant_client as qdb


# ── Output model ──────────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """Holds primary results + substitutes for one medicine or ingredient."""
    medicine_name: str
    primary_hits: list[qdb.SearchResult] = field(default_factory=list)
    substitutes: list[qdb.SearchResult] = field(default_factory=list)
    intent: str = ""

    def best_hit(self) -> qdb.SearchResult | None:
        return self.primary_hits[0] if self.primary_hits else None

    def has_results(self) -> bool:
        return bool(self.primary_hits)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _fetch_substitutes(hit: qdb.SearchResult, top_k: int = 10) -> list[qdb.SearchResult]:
    """
    Find medicines with the same active ingredients as hit.
    Uses ingredient vector search with the source medicine excluded.
    """
    if not hit.active_ingredients:
        return []

    ingredient_text = ", ".join(hit.active_ingredients).lower()
    ing_vec = ingredient_embed(ingredient_text)

    return qdb.ingredient_search(
        query_vector=ing_vec,
        top_k=top_k + 1,
        score_threshold=0.75,
        exclude_name=hit.medicine_name,
    )


def _semantic_fallback(search_text: str, top_k: int = 5) -> list[qdb.SearchResult]:
    """Semantic vector search — used as fallback across all strategies."""
    vec = semantic_embed(search_text)
    return qdb.semantic_search(vec, top_k=top_k, score_threshold=0.25)


# ── Strategy: ingredient_lookup ───────────────────────────────────────────────

def _retrieve_ingredient_lookup(query: ParsedQuery) -> list[RetrievalResult]:
    """
    Handles three sub-cases:
    1. Only active ingredient mentioned → filter search by ingredient name (top_k=10)
    2. Only medicine/brand name mentioned → exact name lookup then semantic fallback
    3. Both mentioned → ingredient filter takes priority
    """
    results = []
    medicines   = query.medicines_mentioned or []
    ingredients = query.active_ingredients_mentioned or []

    # ── Case 1: ingredient-based search ──────────────────────────────────────
    if ingredients:
        for ingredient in ingredients:
            # Primary: payload filter by active_ingredients field
            hits = qdb.fetch_by_ingredient(ingredient, top_k=10)

            # Fallback: semantic search if filter returns nothing
            if not hits:
                hits = _semantic_fallback(
                    f"medicine containing {ingredient} active ingredient",
                    top_k=10,
                )

            substitutes = _fetch_substitutes(hits[0]) if hits else []
            results.append(RetrievalResult(
                medicine_name=ingredient,
                primary_hits=hits,
                substitutes=substitutes,
                intent=query.intent,
            ))
        return results

    # ── Case 2: medicine/brand name search ────────────────────────────────────
    for medicine_name in medicines:
        # Try exact payload match first
        exact = qdb.fetch_by_name(medicine_name)

        if exact:
            substitutes = _fetch_substitutes(exact)
            results.append(RetrievalResult(
                medicine_name=medicine_name,
                primary_hits=[exact],
                substitutes=substitutes,
                intent=query.intent,
            ))
        else:
            # Semantic fallback for fuzzy name match
            hits = _semantic_fallback(
                f"medicine {medicine_name} ingredients composition",
                top_k=5,
            )
            substitutes = _fetch_substitutes(hits[0]) if hits else []
            results.append(RetrievalResult(
                medicine_name=medicine_name,
                primary_hits=hits,
                substitutes=substitutes,
                intent=query.intent,
            ))

    # ── Case 3: nothing extracted — use original question semantically ─────────
    if not results:
        hits = _semantic_fallback(query.original_question, top_k=5)
        results.append(RetrievalResult(
            medicine_name=query.original_question,
            primary_hits=hits,
            substitutes=[],
            intent=query.intent,
        ))

    return results


# ── Strategy: find_substitute ─────────────────────────────────────────────────

def _retrieve_find_substitute(query: ParsedQuery) -> list[RetrievalResult]:
    """
    Fetch source medicine → ingredient similarity search → ranked substitutes.
    Falls back to semantic search if exact name lookup fails.
    """
    results = []
    medicines   = query.medicines_mentioned or []
    ingredients = query.active_ingredients_mentioned or []

    # If only ingredient mentioned (no brand name), find medicines with that ingredient
    if not medicines and ingredients:
        for ingredient in ingredients:
            hits = qdb.fetch_by_ingredient(ingredient, top_k=10)
            if not hits:
                hits = _semantic_fallback(f"medicine with {ingredient}", top_k=5)
            substitutes = _fetch_substitutes(hits[0]) if hits else []
            results.append(RetrievalResult(
                medicine_name=ingredient,
                primary_hits=hits,
                substitutes=substitutes,
                intent=query.intent,
            ))
        return results

    for medicine_name in medicines:
        # Step 1: fetch source medicine
        source = qdb.fetch_by_name(medicine_name)

        if not source:
            # Fuzzy semantic lookup
            hits = _semantic_fallback(medicine_name, top_k=1)
            source = hits[0] if hits else None

        if source:
            substitutes = _fetch_substitutes(source, top_k=10)
            results.append(RetrievalResult(
                medicine_name=medicine_name,
                primary_hits=[source],
                substitutes=substitutes,
                intent=query.intent,
            ))
        else:
            results.append(RetrievalResult(
                medicine_name=medicine_name,
                primary_hits=[],
                substitutes=[],
                intent=query.intent,
            ))

    return results


# ── Strategy: safety_question ─────────────────────────────────────────────────

def _retrieve_safety_question(query: ParsedQuery) -> list[RetrievalResult]:
    """
    Semantic search with full safety context.
    Includes substitutes in case the current medicine is unsafe for the patient.
    Handles both brand names and ingredient names in safety queries.
    """
    results = []
    medicines   = query.medicines_mentioned or []
    ingredients = query.active_ingredients_mentioned or []

    context_parts = []
    if query.symptoms_mentioned:
        context_parts.append(f"condition: {', '.join(query.symptoms_mentioned)}")
    if query.original_question:
        context_parts.append(query.original_question)
    context_str = " ".join(context_parts)

    # Handle ingredient-based safety queries (e.g. "is paracetamol safe for kids?")
    if not medicines and ingredients:
        for ingredient in ingredients:
            hits = qdb.fetch_by_ingredient(ingredient, top_k=5)
            if not hits:
                hits = _semantic_fallback(
                    f"{ingredient} safety contraindications {context_str}", top_k=5
                )
            substitutes = _fetch_substitutes(hits[0]) if hits else []
            results.append(RetrievalResult(
                medicine_name=ingredient,
                primary_hits=hits,
                substitutes=substitutes,
                intent=query.intent,
            ))
        return results

    for medicine_name in medicines:
        search_text = f"{medicine_name} safety contraindications {context_str}"
        hits = _semantic_fallback(search_text, top_k=5)

        # Ensure exact match is always included if it exists
        exact = qdb.fetch_by_name(medicine_name)
        if exact:
            existing_names = {h.medicine_name for h in hits}
            if exact.medicine_name not in existing_names:
                hits = [exact] + hits[:4]

        substitutes = _fetch_substitutes(hits[0]) if hits else []
        results.append(RetrievalResult(
            medicine_name=medicine_name,
            primary_hits=hits,
            substitutes=substitutes,
            intent=query.intent,
        ))

    # No medicine or ingredient — search by full question
    if not results:
        hits = _semantic_fallback(query.original_question, top_k=5)
        results.append(RetrievalResult(
            medicine_name="",
            primary_hits=hits,
            substitutes=[],
            intent=query.intent,
        ))

    return results


# ── Strategy: symptom_search ──────────────────────────────────────────────────

def _retrieve_symptom_search(query: ParsedQuery) -> list[RetrievalResult]:
    """
    Semantic search on symptom/condition description.
    Returns top medicines for the described symptoms.
    No substitutes — we are recommending, not substituting.
    """
    symptom_text = (
        ", ".join(query.symptoms_mentioned)
        if query.symptoms_mentioned
        else query.original_question
    )

    # Try structured query first
    search_text = f"medicine used for treating {symptom_text}"
    hits = _semantic_fallback(search_text, top_k=10)

    # If too few results, retry with broader query
    if len(hits) < 3:
        hits = _semantic_fallback(symptom_text, top_k=10)

    if not hits:
        return []

    return [RetrievalResult(
        medicine_name=hits[0].medicine_name,
        primary_hits=[hits[0]],
        substitutes=hits[1:6],
        intent=query.intent,
    )]


# ── Main router ───────────────────────────────────────────────────────────────

STRATEGY_MAP = {
    "ingredient_lookup": _retrieve_ingredient_lookup,
    "find_substitute":   _retrieve_find_substitute,
    "safety_question":   _retrieve_safety_question,
    "symptom_search":    _retrieve_symptom_search,
}


def retrieve(query: ParsedQuery) -> list[RetrievalResult]:
    """
    Route a ParsedQuery to the correct retrieval strategy.
    Falls back to semantic search if intent is unknown.
    Never returns an empty list — always attempts some retrieval.
    """
    strategy = STRATEGY_MAP.get(query.intent)

    if strategy is None:
        hits = _semantic_fallback(query.original_question, top_k=10)
        return [RetrievalResult(
            medicine_name=query.original_question,
            primary_hits=hits,
            substitutes=[],
            intent="symptom_search",
        )]

    results = strategy(query)

    # Global safety net: if strategy returned nothing, do semantic search
    if not results or not any(r.has_results() for r in results):
        hits = _semantic_fallback(query.original_question, top_k=10)
        return [RetrievalResult(
            medicine_name=query.original_question,
            primary_hits=hits,
            substitutes=[],
            intent=query.intent,
        )]

    return results


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    from app.core.query_understander import understand_query

    test_cases = [
        "What medicines contain the active ingredient paracetamol?",
        "What are the substitutes for Dolo 650?",
        "Is ibuprofen safe for kids?",
        "something for fever and cold",
        "which medicines have amoxicillin?",
    ]

    for q in test_cases:
        query = understand_query(q)
        print(f"\nQuery  : {q}")
        print(f"Intent : {query.intent}")
        print(f"Meds   : {query.medicines_mentioned}")
        print(f"Ingred : {query.active_ingredients_mentioned}")
        results = retrieve(query)
        for r in results:
            print(f"  → {r.medicine_name} | hits: {len(r.primary_hits)} | subs: {len(r.substitutes)}")