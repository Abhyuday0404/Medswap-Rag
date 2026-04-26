"""
ingest.py
Orchestrates the full ingestion pipeline.

Strategy per source type:
  CSV/JSON with active ingredients → direct upsert (NO Groq call)
  CSV/JSON missing active ingredients → Groq normalisation (fallback)
  PDFs → Groq normalisation (always)

Usage:
    python -m app.ingestion.ingest
    python -m app.ingestion.ingest --folder data/raw/new_batch
    python -m app.ingestion.ingest --file data/raw/medicines.csv
    python -m app.ingestion.ingest --skip-pdf   (CSVs/JSONs only)
    python -m app.ingestion.ingest --skip-csv   (PDFs only)
"""

import argparse
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.ingestion.pdf_parser import extract_text_from_pdf, batch_extract_from_folder
from app.ingestion.csv_json_parser import load_csv, load_json, batch_load_from_folder
from app.ingestion.normaliser import (
    MedicineRecord,
    normalise_from_text,
    normalise_from_raw_dict,
)

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
RAW_DATA_FOLDER   = "data/raw"
QDRANT_URL        = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY    = os.environ.get("QDRANT_API_KEY", "")
COLLECTION_NAME   = "medicines"
GROQ_MODEL        = "llama-3.3-70b-versatile"
EMBEDDING_DIM     = 768

# Keep small for Qdrant Cloud — large batches cause write timeouts
UPSERT_BATCH_SIZE = 10
MAX_RETRIES       = 3
RETRY_WAIT_SECS   = 2   # multiplied by attempt number: 2s, 4s, 6s


# ── Embedding ─────────────────────────────────────────────────────────────────

_embedding_model = None


def get_embedding_fast(text: str) -> list[float]:
    """
    Embed text using fastembed. No PyTorch required.
    Model loads once per session and is reused on all subsequent calls.
    """
    global _embedding_model
    if _embedding_model is None:
        from fastembed import TextEmbedding
        print("[INFO] Loading embedding model (first call only)...")
        _embedding_model = TextEmbedding(model_name="nomic-ai/nomic-embed-text-v1.5")
        print("[OK] Embedding model loaded.")
    vector = next(_embedding_model.embed([text]))
    return vector.tolist()


# ── Qdrant ────────────────────────────────────────────────────────────────────

def get_qdrant_client() -> QdrantClient:
    """Return a Qdrant client with extended timeout for cloud connections."""
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    return QdrantClient(url=QDRANT_URL, timeout=60)


def ensure_collection(qdrant: QdrantClient):
    """Create the medicines collection if it doesn't exist."""
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"[INFO] Collection '{COLLECTION_NAME}' already exists.")
        return
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "semantic":   VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            "ingredient": VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        },
    )
    print(f"[OK] Created Qdrant collection: '{COLLECTION_NAME}'")


def upsert_batch(points: list[PointStruct], qdrant: QdrantClient):
    """
    Upsert a batch of points into Qdrant with exponential backoff retry.
    Handles transient write timeouts common with Qdrant Cloud.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            return
        except Exception as e:
            if attempt == MAX_RETRIES:
                print(f"[ERROR] Upsert failed after {MAX_RETRIES} attempts: {e}")
                raise
            wait = RETRY_WAIT_SECS * attempt
            print(f"[RETRY] Attempt {attempt} failed ({type(e).__name__}). Retrying in {wait}s...")
            time.sleep(wait)


# ── Record → Qdrant point ─────────────────────────────────────────────────────

def record_to_point(record: MedicineRecord) -> PointStruct:
    """Embed a MedicineRecord into a Qdrant PointStruct (two vectors)."""
    semantic_vec   = get_embedding_fast(record.semantic_embedding_text())
    ingredient_vec = get_embedding_fast(record.ingredient_embedding_text())

    payload = record.to_dict()
    payload.pop("raw_text", None)  # raw_text already encoded into semantic vector

    return PointStruct(
        id=str(uuid.uuid4()),
        vector={"semantic": semantic_vec, "ingredient": ingredient_vec},
        payload=payload,
    )


# ── Raw dict → MedicineRecord (without Groq) ─────────────────────────────────

def raw_dict_to_record(raw: dict) -> MedicineRecord | None:
    """
    Convert a raw dict from csv_json_parser directly to a MedicineRecord.
    Used when active_ingredients are already present — NO Groq call needed.
    Returns None if name or active ingredients are missing.
    """
    name   = (raw.get("medicine_name") or "").strip()
    active = raw.get("active_ingredients") or []

    if not name or not active:
        return None

    return MedicineRecord(
        medicine_name=name,
        brand_names=raw.get("brand_names") or [],
        active_ingredients=active,
        inactive_ingredients=raw.get("inactive_ingredients") or [],
        drug_class=raw.get("drug_class") or "",
        therapeutic_use=raw.get("therapeutic_use") or "",
        dosage_forms=raw.get("dosage_forms") or [],
        dosage_strength=raw.get("dosage_strength") or "",
        contraindications=raw.get("contraindications") or "",
        manufacturer=raw.get("manufacturer") or "",
        source_file=raw.get("source_file") or "",
        source_type=raw.get("source_type") or "csv",
        raw_text=raw.get("raw_text") or "",
    )


# ── Pipeline runners ──────────────────────────────────────────────────────────

def ingest_pdfs(folder: str, groq_client: Groq, qdrant: QdrantClient) -> int:
    """Extract → Groq normalise → embed → upsert all PDFs in folder."""
    pdf_texts = batch_extract_from_folder(folder)
    success = 0

    for filename, raw_text in pdf_texts.items():
        print(f"\n[PDF] Processing: {filename}")
        record = normalise_from_text(
            raw_text=raw_text,
            source_file=filename,
            source_type="pdf",
            client=groq_client,
        )
        if record:
            point = record_to_point(record)
            upsert_batch([point], qdrant)
            print(f"[OK] Upserted: {record.medicine_name}")
            success += 1
        else:
            print(f"[SKIP] Could not normalise: {filename}")

    return success


def ingest_structured(folder: str, groq_client: Groq, qdrant: QdrantClient) -> int:
    """
    Load → direct map → embed → batch upsert all CSVs and JSONs.

    For records WITH active ingredients  → direct map, zero Groq calls.
    For records WITHOUT active ingredients → Groq fallback.

    Upserts in batches of UPSERT_BATCH_SIZE with retry on timeout.
    """
    raw_records = batch_load_from_folder(folder)
    if not raw_records:
        return 0

    total      = len(raw_records)
    success    = 0
    groq_calls = 0
    skipped    = 0
    batch      = []

    print(f"\n[CSV/JSON] Ingesting {total} records...")

    for i, raw in enumerate(raw_records, 1):
        name = raw.get("medicine_name") or "unknown"

        # ── Direct mapping (no Groq) ──────────────────────────────────────────
        record = raw_dict_to_record(raw)

        # ── Groq fallback only if active ingredients are missing ──────────────
        if record is None:
            record = normalise_from_raw_dict(raw_dict=raw, client=groq_client)
            if record:
                groq_calls += 1

        if record is None:
            skipped += 1
            continue

        try:
            point = record_to_point(record)
            batch.append(point)
            success += 1
        except Exception as e:
            print(f"[ERROR] Embedding failed for {name}: {e}")
            skipped += 1
            continue

        # Flush batch to Qdrant
        if len(batch) >= UPSERT_BATCH_SIZE:
            try:
                upsert_batch(batch, qdrant)
            except Exception as e:
                print(f"[ERROR] Batch upsert failed, skipping batch: {e}")
                skipped += len(batch)
                success -= len(batch)
            batch = []

            if i % 100 == 0:
                print(
                    f"[PROGRESS] {i}/{total} | "
                    f"Upserted: {success} | "
                    f"Groq calls: {groq_calls} | "
                    f"Skipped: {skipped}"
                )

    # Flush remaining points
    if batch:
        try:
            upsert_batch(batch, qdrant)
        except Exception as e:
            print(f"[ERROR] Final batch upsert failed: {e}")
            skipped += len(batch)
            success -= len(batch)

    print(f"\n[CSV/JSON DONE]")
    print(f"  Total records   : {total}")
    print(f"  Upserted        : {success}")
    print(f"  Groq calls used : {groq_calls}")
    print(f"  Skipped         : {skipped}")

    return success


def ingest_single_file(file_path: str, groq_client: Groq, qdrant: QdrantClient) -> int:
    """Ingest a single PDF, CSV, or JSON file."""
    path = Path(file_path)
    ext  = path.suffix.lower()

    if ext == ".pdf":
        raw_text = extract_text_from_pdf(file_path)
        record = normalise_from_text(
            raw_text=raw_text,
            source_file=path.name,
            source_type="pdf",
            client=groq_client,
        )
        if record:
            point = record_to_point(record)
            upsert_batch([point], qdrant)
            print(f"[OK] Upserted: {record.medicine_name}")
            return 1
        return 0

    elif ext in (".csv", ".json"):
        raw_records = load_csv(file_path) if ext == ".csv" else load_json(file_path)
        count = 0
        batch = []
        for raw in raw_records:
            record = raw_dict_to_record(raw) or normalise_from_raw_dict(raw_dict=raw, client=groq_client)
            if record:
                batch.append(record_to_point(record))
                count += 1
            if len(batch) >= UPSERT_BATCH_SIZE:
                upsert_batch(batch, qdrant)
                batch = []
        if batch:
            upsert_batch(batch, qdrant)
        print(f"[OK] Upserted {count} records from {path.name}")
        return count

    else:
        print(f"[ERROR] Unsupported file type: {ext}")
        return 0


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MedSwap ingestion pipeline")
    parser.add_argument("--folder",   type=str, default=RAW_DATA_FOLDER,
                        help="Folder containing PDFs/CSVs/JSONs to ingest")
    parser.add_argument("--file",     type=str, default=None,
                        help="Ingest a single file instead of a folder")
    parser.add_argument("--skip-pdf", action="store_true",
                        help="Skip PDF files (use when PDFs already ingested)")
    parser.add_argument("--skip-csv", action="store_true",
                        help="Skip CSV/JSON files")
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY not set in environment.")

    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    qdrant      = get_qdrant_client()
    ensure_collection(qdrant)

    print("\n" + "=" * 60)
    print("  MedSwap Ingestion Pipeline")
    print("=" * 60)

    if args.file:
        print(f"\n[MODE] Single file: {args.file}")
        count = ingest_single_file(args.file, groq_client, qdrant)
        print(f"\n[DONE] Ingested {count} record(s)")
    else:
        print(f"\n[MODE] Folder: {args.folder}")
        pdf_count = 0
        csv_count = 0

        if not args.skip_pdf:
            pdf_count = ingest_pdfs(args.folder, groq_client, qdrant)
        else:
            print("[SKIP] PDF ingestion skipped.")

        if not args.skip_csv:
            csv_count = ingest_structured(args.folder, groq_client, qdrant)
        else:
            print("[SKIP] CSV/JSON ingestion skipped.")

        total = pdf_count + csv_count
        print(f"\n{'='*60}")
        print(f"[DONE] Total upserted : {total}")
        print(f"       PDFs           : {pdf_count}")
        print(f"       CSV/JSON       : {csv_count}")

    print("\nQdrant collection stats:")
    info = qdrant.get_collection(COLLECTION_NAME)
    print(f"  Points count: {info.points_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()