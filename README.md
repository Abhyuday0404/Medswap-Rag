# MedSwap

A medicine information and substitution assistant for India. Ask about a medicine, an ingredient or a symptom, and it retrieves matching records and lists alternatives with similar active ingredients.

> For general awareness only. This is a student project, not medical advice. Check any substitute with a doctor or pharmacist.

## How it works

1. **Understand the query.** Groq classifies the question as an ingredient lookup, substitute search, safety question or symptom search, and extracts medicine and ingredient names. Rules act as a fallback.
2. **Retrieve.** Qdrant stores two vectors per medicine, one for meaning and one for ingredients. Exact name and ingredient filters run first, with semantic search as the fallback.
3. **Find substitutes.** Ingredient vectors are compared, and only matches scoring 0.75 or higher are kept.
4. **Answer.** Llama 3.3 70B on Groq is instructed to use only the retrieved records. Responses include a disclaimer.

## Stack

Python, FastAPI, Qdrant, Groq (Llama 3.3 70B), fastembed (`nomic-embed-text-v1.5`), pandas, PyMuPDF. The interface is React, Vite and Tailwind CSS.

## Run the API

You need a Groq API key and a Qdrant instance.

```bash
git clone https://github.com/Abhyuday0404/Medswap-Rag.git
cd Medswap-Rag
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then add your keys
```

The dataset is not in this repository. Put your medicines CSV in `data/raw/`, then load it and start the server:

```bash
python -m app.ingestion.ingest --file data/raw/medicines.csv
python create_indexes.py
uvicorn app.main:app --reload --port 8000
```

API docs are at `http://localhost:8000/docs`.

| Endpoint | Purpose |
| :-- | :-- |
| `POST /query/text` | Ask a question, for example `{"text": "Alternative to Crocin?"}` |
| `GET /query/health` | Check the API and the number of indexed records |

## Status

- As of April 2026, 31,420 of about 248,000 usable records were indexed.
- PDF parsing code exists but has no API endpoint yet.
- The frontend source is in `frontend/`, but its `package.json` is not committed yet, so it can't be installed from a fresh clone.

More detail is in the [implementation report](IMPLEMENTATION_REPORT.md).
