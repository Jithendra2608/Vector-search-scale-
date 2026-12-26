from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from app.core.db import get_qdrant
from app.services.searcher import SearchService

router = APIRouter(prefix="/api/search", tags=["Search"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("")
def search_library(req: SearchRequest, client: QdrantClient = Depends(get_qdrant)):
    try:
        return SearchService(client).search(query=req.query, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not reach the search database. Start Qdrant with docker compose, then try again.",
        ) from exc
