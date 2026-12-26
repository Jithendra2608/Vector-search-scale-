import io
import json
import random

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from app.core.config import settings
from app.core.db import get_qdrant
from app.services.ingester import IngestionService

router = APIRouter(prefix="/api/ingest", tags=["Ingestion"])


class SyntheticIngestRequest(BaseModel):
    num_documents: int = Field(default=1000, ge=50, le=5000)
    chunk_size: int = Field(default=80, ge=20, le=500)
    overlap: int = Field(default=15, ge=0, le=100)
    recreate_collection: bool = True


def _validate_chunking(chunk_size: int, overlap: int) -> None:
    if overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="Snippet overlap must be smaller than snippet length.",
        )


def _run_ingest(
    client: QdrantClient,
    texts: list[str],
    chunk_size: int,
    overlap: int,
    recreate_collection: bool,
) -> dict:
    _validate_chunking(chunk_size, overlap)
    if not texts:
        raise HTTPException(status_code=400, detail="No readable text found in those documents.")
    try:
        return IngestionService(client).ingest_documents(
            raw_texts=texts,
            chunk_size=chunk_size,
            overlap=overlap,
            recreate_collection=recreate_collection,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not reach the search database. Start Qdrant with docker compose, then try again.",
        ) from exc


def _extract_texts_from_json(data: object, text_column: str) -> list[str]:
    if isinstance(data, list):
        texts: list[str] = []
        for item in data:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                value = item.get(text_column) or item.get("content") or item.get("body") or item.get("text")
                if value is None:
                    continue
                texts.append(str(value))
        return texts
    raise ValueError("JSON must be a list of strings or objects.")


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    text_column: str = "text",
    chunk_size: int = 100,
    overlap: int = 20,
    recreate_collection: bool = False,
    client: QdrantClient = Depends(get_qdrant),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File is too large. Please keep uploads under 15 MB.")

    filename = (file.filename or "").lower()

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
            if text_column not in df.columns:
                str_cols = df.select_dtypes(include=["object", "string"]).columns
                if len(str_cols) == 0:
                    raise ValueError(f"Could not find a text column named '{text_column}'.")
                text_column = str(str_cols[0])
            raw_texts = df[text_column].dropna().astype(str).tolist()
        elif filename.endswith(".json"):
            data = json.loads(content.decode("utf-8"))
            raw_texts = _extract_texts_from_json(data, text_column)
        else:
            raise ValueError("Please upload a .csv or .json file.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read that file: {exc}") from exc

    return _run_ingest(client, raw_texts, chunk_size, overlap, recreate_collection)


@router.post("/synthetic")
def ingest_synthetic_dataset(
    req: SyntheticIngestRequest,
    client: QdrantClient = Depends(get_qdrant),
):
    topics = [
        "how teams keep servers agreeing during outages",
        "finding similar ideas quickly in a large document library",
        "saving memory by storing compact versions of meaning",
        "tiny yes-or-no fingerprints for ultra-fast matching",
        "how language models pay attention to the right words",
        "keeping websites responsive under heavy traffic",
        "choosing storage layouts for fast writes vs fast reads",
        "keeping database updates safe if a machine crashes",
        "running math quickly on graphics cards",
        "how services talk to each other over the network",
    ]
    modifiers = [
        "when lots of people search at once",
        "if answers must appear in a blink",
        "across several computers in the cloud",
        "on a laptop with limited memory",
        "while new documents are still being added",
        "when we care more about accuracy than speed",
    ]

    random.seed(42)
    synthetic_docs = [
        (
            f"Field notes #{i}: A practical look at {random.choice(topics)} {random.choice(modifiers)}. "
            f"The same idea also shows up when {random.choice(topics)} is combined with "
            f"{random.choice(modifiers)} (example {random.randint(1000, 9999)})."
        )
        for i in range(req.num_documents)
    ]

    return _run_ingest(
        client,
        synthetic_docs,
        req.chunk_size,
        req.overlap,
        req.recreate_collection,
    )
