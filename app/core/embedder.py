"""
embedder.py
Singleton wrapper around fastembed (by Qdrant).
No PyTorch dependency — works natively on Windows, Linux, and Mac.

Model: nomic-ai/nomic-embed-text-v1.5 (fastembed version)
Dim:   768
"""

from __future__ import annotations
import threading
from fastembed import TextEmbedding

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME    = "nomic-ai/nomic-embed-text-v1.5"
EMBEDDING_DIM = 768

# nomic-embed-text uses task prefixes for better retrieval accuracy
SEMANTIC_PREFIX   = "search_query: "
INGREDIENT_PREFIX = "search_document: "


class Embedder:
    """
    Thread-safe singleton embedder backed by fastembed.
    Use Embedder.get() to obtain the shared instance.
    """

    _instance: "Embedder | None" = None
    _lock = threading.Lock()

    def __init__(self):
        print(f"[Embedder] Loading model: {MODEL_NAME} ...")
        self._model = TextEmbedding(model_name=MODEL_NAME)
        print(f"[Embedder] Model ready. Embedding dim: {EMBEDDING_DIM}")

    @classmethod
    def get(cls) -> "Embedder":
        """Return shared instance, creating it on first call."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _embed(self, text: str, prefix: str) -> list[float]:
        """Embed a single string with a task prefix."""
        prefixed = prefix + text.strip()
        # fastembed returns a generator of numpy arrays
        vector = next(self._model.embed([prefixed]))
        return vector.tolist()

    def semantic_embed(self, text: str) -> list[float]:
        """
        Embed a patient query or medicine description.
        Use for: open questions, symptoms, safety queries.
        """
        return self._embed(text, SEMANTIC_PREFIX)

    def ingredient_embed(self, text: str) -> list[float]:
        """
        Embed an active-ingredient string for similarity search.
        Input: comma-separated ingredient names.
        Use for: find-similar-medicines lookups.
        """
        return self._embed(text, INGREDIENT_PREFIX)

    def batch_semantic_embed(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts at once — faster than looping."""
        prefixed = [SEMANTIC_PREFIX + t.strip() for t in texts]
        return [v.tolist() for v in self._model.embed(prefixed)]

    def batch_ingredient_embed(self, texts: list[str]) -> list[list[float]]:
        prefixed = [INGREDIENT_PREFIX + t.strip() for t in texts]
        return [v.tolist() for v in self._model.embed(prefixed)]


# ── Module-level convenience functions ───────────────────────────────────────

def semantic_embed(text: str) -> list[float]:
    return Embedder.get().semantic_embed(text)


def ingredient_embed(text: str) -> list[float]:
    return Embedder.get().ingredient_embed(text)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    e = Embedder.get()
    v1 = e.semantic_embed("what is paracetamol used for?")
    v2 = e.ingredient_embed("paracetamol, caffeine")
    print(f"Semantic vector dim : {len(v1)}")
    print(f"Ingredient vector dim: {len(v2)}")
    print(f"First 5 values (semantic): {v1[:5]}")