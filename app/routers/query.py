"""
routers/query.py
Main query endpoint router for handling text and PDF queries.
"""

from fastapi import APIRouter, HTTPException
from app.models.schemas import TextQueryRequest, QueryResponse
from app.core.query_understander import understand_query
from app.core.retriever import retrieve
from app.core.responder import generate_response
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/text", response_model=QueryResponse)
async def query_text(request: TextQueryRequest):
    """
    Handle text-based queries from patients.
    """
    try:
        # Understand user intent
        parsed_query = understand_query(request.text)
        logger.info(f"Query: {request.text} | Intent: {parsed_query.intent}")
        
        # Retrieve relevant medicines
        retrieval_results = retrieve(parsed_query)
        
        # Generate LLM response
        response = generate_response(
            query=parsed_query,
            results=retrieval_results
        )
        
        return response
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health():
    """Health check endpoint."""
    try:
        from app.core.qdrant_client import get_qdrant_client
        
        qdrant = get_qdrant_client()
        info = qdrant.get_collection("medicines")
        return {
            "status": "ok",
            "qdrant_points": info.points_count,
            "collection": "medicines",
            "version": "1.0.0"
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }