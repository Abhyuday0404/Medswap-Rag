"""
qdrant_client.py
Thin wrapper around the Qdrant client with fuzzy name matching.

Key fix over previous version:
  fetch_by_name() now tries multiple strategies in order:
    1. Exact match
    2. Prefix/contains match via scroll + Python filter
    3. Semantic vector search as final fallback
  This means "Dolo 650" will match "Dolo 650 Tablet", "Dolo-650", etc.
"""

from __future__ import annotations
import os
import re
from dataclasses import dataclass
from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    FieldCondition,
    MatchAny,
    MatchValue,
    NamedVector,
    PointStruct,
    VectorParams,
)

COLLECTION_NAME = "medicines"
EMBEDDING_DIM   = 768


# ── Search result model ───────────────────────────────────────────────────────

@dataclass
class SearchResult:
    id: str
    score: float
    medicine_name: str
    active_ingredients: list[str]
    inactive_ingredients: list[str]
    brand_names: list[str]
    drug_class: str
    therapeutic_use: str
    dosage_forms: list[str]
    dosage_strength: str
    contraindications: str
    manufacturer: str
    source_file: str

    @classmethod
    def from_hit(cls, hit) -> "SearchResult":
        p = hit.payload or {}
        # score may not exist on scroll results — default to 1.0
        score = getattr(hit, "score", 1.0) or 1.0
        return cls(
            id=str(hit.id),
            score=round(float(score), 4),
            medicine_name=p.get("medicine_name", ""),
            active_ingredients=p.get("active_ingredients", []),
            inactive_ingredients=p.get("inactive_ingredients", []),
            brand_names=p.get("brand_names", []),
            drug_class=p.get("drug_class", ""),
            therapeutic_use=p.get("therapeutic_use", ""),
            dosage_forms=p.get("dosage_forms", []),
            dosage_strength=p.get("dosage_strength", ""),
            contraindications=p.get("contraindications", ""),
            manufacturer=p.get("manufacturer", ""),
            source_file=p.get("source_file", ""),
        )

    def to_context_string(self) -> str:
        """Format as a readable context block for the LLM prompt."""
        ingredients = ", ".join(self.active_ingredients) if self.active_ingredients else "Not specified"
        return (
            f"Medicine: {self.medicine_name}\n"
            f"Active Ingredients: {ingredients}\n"
            f"Inactive Ingredients: {', '.join(self.inactive_ingredients) or 'Not specified'}\n"
            f"Drug Class: {self.drug_class or 'Not specified'}\n"
            f"Therapeutic Use: {self.therapeutic_use or 'Not specified'}\n"
            f"Dosage Forms: {', '.join(self.dosage_forms) or 'Not specified'}\n"
            f"Strength: {self.dosage_strength or 'Not specified'}\n"
            f"Contraindications: {self.contraindications or 'Not specified'}\n"
            f"Manufacturer: {self.manufacturer or 'Not specified'}\n"
        )


# ── Client singleton ──────────────────────────────────────────────────────────

_client: _QdrantClient | None = None


def get_client() -> _QdrantClient:
    """Return a shared Qdrant client with extended timeout."""
    global _client
    if _client is None:
        url     = os.environ.get("QDRANT_URL", "http://localhost:6333")
        api_key = os.environ.get("QDRANT_API_KEY", "")
        _client = _QdrantClient(
            url=url,
            api_key=api_key if api_key else None,
            timeout=60,
        )
    return _client


# ── Name normalisation ────────────────────────────────────────────────────────

def _normalise_name(name: str) -> str:
    """Lowercase, strip extra spaces, remove common suffixes for comparison."""
    name = name.lower().strip()
    # Remove trailing form descriptors for matching purposes
    name = re.sub(r"\s+(tablet|tablets|capsule|capsules|syrup|injection|cream|gel|drops|spray|ointment|suspension|solution|sachet|patch|inhaler|rotacap|respules?)\s*$", "", name)
    name = re.sub(r"[-_]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _name_matches(stored_name: str, query_name: str) -> bool:
    """
    Check if stored_name matches query_name using multiple strategies:
    1. Exact lowercase match
    2. Normalised match (removes Tablet/Capsule etc.)
    3. Query is a prefix of stored name
    4. Stored name starts with query tokens
    """
    s = stored_name.lower().strip()
    q = query_name.lower().strip()

    if s == q:
        return True
    if _normalise_name(s) == _normalise_name(q):
        return True
    if s.startswith(q):
        return True
    # "Dolo 650" matches "Dolo 650 Tablet" — check if all query words appear at start
    q_tokens = q.split()
    s_tokens = s.split()
    if s_tokens[:len(q_tokens)] == q_tokens:
        return True

    return False


# ── Search methods ────────────────────────────────────────────────────────────

def semantic_search(
    query_vector: list[float],
    top_k: int = 10,
    score_threshold: float = 0.25,
) -> list[SearchResult]:
    """
    Search the semantic vector space.
    Used for open questions, symptom queries, safety questions.
    """
    client = get_client()
    hits = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=NamedVector(name="semantic", vector=query_vector),
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )
    return [SearchResult.from_hit(h) for h in hits]


def ingredient_search(
    query_vector: list[float],
    top_k: int = 10,
    score_threshold: float = 0.75,
    exclude_name: str | None = None,
) -> list[SearchResult]:
    """
    Search the ingredient vector space to find similar medicines.
    Used for find_substitute queries.
    """
    client = get_client()

    query_filter = None
    if exclude_name:
        query_filter = Filter(
            must_not=[
                FieldCondition(
                    key="medicine_name",
                    match=MatchValue(value=exclude_name),
                )
            ]
        )

    hits = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=NamedVector(name="ingredient", vector=query_vector),
        limit=top_k,
        score_threshold=score_threshold,
        query_filter=query_filter,
        with_payload=True,
    )
    return [SearchResult.from_hit(h) for h in hits]


def fetch_by_name(medicine_name: str) -> SearchResult | None:
    """
    Fuzzy name lookup — tries multiple matching strategies in order.

    Strategy 1: Exact Qdrant payload match (fastest)
    Strategy 2: Prefix scan — scroll up to 200 records and match in Python
    Strategy 3: Semantic vector search as final fallback

    This ensures "Dolo 650" matches "Dolo 650 Tablet", "Dolo-650", etc.
    """
    client = get_client()

    # ── Strategy 1: exact match ───────────────────────────────────────────────
    try:
        results, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="medicine_name",
                        match=MatchValue(value=medicine_name),
                    )
                ]
            ),
            limit=1,
            with_payload=True,
            with_vectors=True,
        )
        if results:
            return SearchResult.from_hit(results[0])
    except Exception:
        pass

    # ── Strategy 2: prefix/fuzzy scan ────────────────────────────────────────
    # Scroll through a batch and match in Python using _name_matches()
    # We use the first word of the medicine name to narrow the scroll
    first_word = medicine_name.strip().split()[0] if medicine_name.strip() else ""

    try:
        # Fetch up to 500 records — enough to find most medicine variations
        # In a real production system you'd use a full-text index here
        offset = None
        batch_size = 200
        checked = 0
        max_check = 1000  # don't scan the entire collection

        while checked < max_check:
            scroll_results, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )

            if not scroll_results:
                break

            for point in scroll_results:
                stored = (point.payload or {}).get("medicine_name", "")
                if _name_matches(stored, medicine_name):
                    return SearchResult.from_hit(point)

            checked += len(scroll_results)
            if next_offset is None:
                break
            offset = next_offset

    except Exception:
        pass

    # ── Strategy 3: semantic vector search fallback ───────────────────────────
    try:
        from app.core.embedder import semantic_embed
        vec = semantic_embed(f"medicine {medicine_name}")
        hits = semantic_search(vec, top_k=5, score_threshold=0.3)
        # Only return if the top hit name is reasonably close
        if hits:
            top = hits[0]
            if _name_matches(top.medicine_name, medicine_name) or \
               medicine_name.lower() in top.medicine_name.lower():
                return top
    except Exception:
        pass

    return None


def fetch_by_ingredient(ingredient: str, top_k: int = 10) -> list[SearchResult]:
    """
    Filter-based scroll to find all medicines containing a specific active ingredient.
    Tries exact match first, then partial word match via Python filtering.

    Args:
        ingredient: Active ingredient name (lowercase).
        top_k: Max results to return.
    """
    client = get_client()
    ingredient_lower = ingredient.lower().strip()

    # ── Exact filter match ────────────────────────────────────────────────────
    try:
        results, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="active_ingredients",
                        match=MatchAny(any=[ingredient_lower]),
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        if results:
            return [SearchResult.from_hit(r) for r in results]
    except Exception:
        pass

    # ── Partial scan fallback — ingredient name appears inside stored ingredient ─
    # e.g. "paracetamol" should match stored "paracetamol 500mg" if normaliser
    # didn't strip dosage properly
    try:
        found = []
        offset = None
        checked = 0
        max_check = 2000

        while len(found) < top_k and checked < max_check:
            scroll_results, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=200,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            if not scroll_results:
                break

            for point in scroll_results:
                payload_ingredients = (point.payload or {}).get("active_ingredients", [])
                for stored_ing in payload_ingredients:
                    if ingredient_lower in stored_ing.lower() or stored_ing.lower() in ingredient_lower:
                        found.append(SearchResult.from_hit(point))
                        break
                if len(found) >= top_k:
                    break

            checked += len(scroll_results)
            if next_offset is None or len(found) >= top_k:
                break
            offset = next_offset

        if found:
            return found

    except Exception:
        pass

    return []


def collection_stats() -> dict:
    """Return basic stats about the medicines collection."""
    client = get_client()
    info = client.get_collection(COLLECTION_NAME)
    return {
        "points_count": info.points_count,
        "collection_name": COLLECTION_NAME,
        "status": str(info.status),
    }