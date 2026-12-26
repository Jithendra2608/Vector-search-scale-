import random

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from app.core.config import settings
from app.core.db import get_qdrant
from app.services.benchmarker import BenchmarkService

router = APIRouter(prefix="/api/bench", tags=["Benchmarking"])

DEFAULT_BENCHMARK_QUERIES = [
    "How do we find similar documents without checking every one?",
    "Can we keep answers accurate while using less memory?",
    "What happens if we shrink meaning down to tiny fingerprints?",
    "How do computers stay in agreement when the network is unreliable?",
    "How can a language model keep track of recent words efficiently?",
    "When is a tree-like store better than a log-like store?",
    "How do services send compact messages quickly?",
    "How can a computer wait for many network events at once?",
    "How do databases keep data safe after a crash?",
    "How do we balance getting the right answer with answering quickly?",
]


class BenchmarkRequest(BaseModel):
    m: int = Field(default=16, ge=4, le=128)
    ef_construct: int = Field(default=100, ge=16, le=512)
    quantization: str = Field(default="none", pattern="^(none|sq8|bq)$")
    ef_search_list: list[int] = Field(default=[8, 16, 32, 64, 128, 256])
    top_k: int = Field(default=10, ge=1, le=100)
    num_queries: int = Field(default=30, ge=5, le=200)
    custom_queries: list[str] | None = None


def _friendly_db_error(exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="Could not reach the search database. Start Qdrant with docker compose, then try again.",
    )


@router.get("/status")
def get_collection_status(client: QdrantClient = Depends(get_qdrant)):
    try:
        exists = client.collection_exists(settings.COLLECTION_NAME)
        if not exists:
            return {
                "exists": False,
                "points_count": 0,
                "status": "empty",
                "online": True,
                "dimension": settings.VECTOR_DIMENSION,
                "model": settings.EMBEDDING_MODEL,
            }

        info = client.get_collection(settings.COLLECTION_NAME)
        return {
            "exists": True,
            "points_count": info.points_count or 0,
            "status": str(info.status.value) if info.status else "unknown",
            "online": True,
            "dimension": settings.VECTOR_DIMENSION,
            "model": settings.EMBEDDING_MODEL,
        }
    except Exception:
        return {
            "exists": False,
            "points_count": 0,
            "status": "offline",
            "online": False,
            "dimension": settings.VECTOR_DIMENSION,
            "model": settings.EMBEDDING_MODEL,
            "message": "Search database is offline.",
        }


@router.post("/run")
def run_benchmark(req: BenchmarkRequest, client: QdrantClient = Depends(get_qdrant)):
    try:
        if not client.collection_exists(settings.COLLECTION_NAME):
            raise HTTPException(status_code=400, detail="Add documents first, then run a test.")
    except HTTPException:
        raise
    except Exception as exc:
        raise _friendly_db_error(exc) from exc

    if req.custom_queries:
        queries = [q for q in req.custom_queries if q and q.strip()]
        if not queries:
            raise HTTPException(status_code=400, detail="Your custom questions were empty.")
    else:
        random.seed(101)
        queries = [f"{random.choice(DEFAULT_BENCHMARK_QUERIES)} (variant {i})" for i in range(req.num_queries)]

    try:
        return BenchmarkService(client).run_benchmark_suite(
            query_texts=queries,
            top_k=req.top_k,
            ef_search_list=sorted(req.ef_search_list),
            m=req.m,
            ef_construct=req.ef_construct,
            quantization=req.quantization,
        )
    except (ValueError, TimeoutError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise _friendly_db_error(exc) from exc


@router.post("/compare-quantization")
def compare_all_quantizations(
    m: int = 16,
    ef_construct: int = 100,
    top_k: int = 10,
    num_queries: int = 25,
    client: QdrantClient = Depends(get_qdrant),
):
    try:
        if not client.collection_exists(settings.COLLECTION_NAME):
            raise HTTPException(status_code=400, detail="Add documents first, then compare memory modes.")
    except HTTPException:
        raise
    except Exception as exc:
        raise _friendly_db_error(exc) from exc

    random.seed(101)
    queries = [f"{random.choice(DEFAULT_BENCHMARK_QUERIES)} (variant {i})" for i in range(num_queries)]
    bench_service = BenchmarkService(client)
    ef_list = [8, 16, 32, 64, 128]
    comparison = {}

    try:
        for mode in ["none", "sq8", "bq"]:
            comparison[mode] = bench_service.run_benchmark_suite(
                query_texts=queries,
                top_k=top_k,
                ef_search_list=ef_list,
                m=m,
                ef_construct=ef_construct,
                quantization=mode,
            )
    except (ValueError, TimeoutError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise _friendly_db_error(exc) from exc

    return {
        "m": m,
        "ef_construct": ef_construct,
        "top_k": top_k,
        "num_queries": num_queries,
        "profiles": comparison,
    }
