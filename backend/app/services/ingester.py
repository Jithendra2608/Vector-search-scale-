import time
import uuid

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.services.embedder import EmbeddingService
from app.services.pipeline import step


class IngestionService:
    def __init__(self, client: QdrantClient):
        self.client = client
        self.collection_name = settings.COLLECTION_NAME

    def init_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)

        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=settings.VECTOR_DIMENSION,
                    distance=models.Distance.COSINE,
                    on_disk=False,
                ),
                hnsw_config=models.HnswConfigDiff(
                    m=16,
                    ef_construct=100,
                    full_scan_threshold=10,
                ),
            )

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
        words = text.split()
        if not words:
            return []
        if overlap >= chunk_size:
            raise ValueError("Snippet overlap must be smaller than snippet length.")
        if len(words) <= chunk_size:
            return [text.strip()]

        chunks = []
        step_size = chunk_size - overlap
        for i in range(0, len(words), step_size):
            chunk = " ".join(words[i : i + chunk_size]).strip()
            if chunk:
                chunks.append(chunk)
            if i + chunk_size >= len(words):
                break
        return chunks

    def ingest_documents(
        self,
        raw_texts: list[str],
        chunk_size: int = 100,
        overlap: int = 20,
        batch_size: int = 128,
        recreate_collection: bool = False,
    ) -> dict:
        documents = [text.strip() for text in raw_texts if text and str(text).strip()]
        pipeline = [
            step(
                "receive",
                "Received documents",
                f"{len(documents)} usable document{'s' if len(documents) != 1 else ''} ready to process.",
            )
        ]

        t_prepare = time.perf_counter()
        self.init_collection(recreate=recreate_collection)
        pipeline.append(
            step(
                "prepare",
                "Prepared the search library",
                "Created a fresh library" if recreate_collection else "Using the current library",
                (time.perf_counter() - t_prepare) * 1000,
            )
        )

        t_chunk = time.perf_counter()
        all_chunks: list[str] = []
        for text in documents:
            all_chunks.extend(self.chunk_text(text, chunk_size=chunk_size, overlap=overlap))

        total_chunks = len(all_chunks)
        pipeline.append(
            step(
                "chunk",
                "Split text into snippets",
                f"{total_chunks} overlapping snippets (about {chunk_size} words each).",
                (time.perf_counter() - t_chunk) * 1000,
            )
        )

        if total_chunks == 0:
            return {
                "status": "empty",
                "documents_received": len(documents),
                "total_vectors_ingested": 0,
                "embedding_time_sec": 0,
                "db_upsert_time_sec": 0,
                "throughput_vectors_per_sec": 0,
                "pipeline": pipeline
                + [
                    step(
                        "embed",
                        "Turn snippets into meaning",
                        "No text to convert.",
                        0,
                        "error",
                    )
                ],
            }

        total_embed_time = 0.0
        total_upsert_time = 0.0

        for start_idx in range(0, total_chunks, batch_size):
            batch_texts = all_chunks[start_idx : start_idx + batch_size]
            vectors, embed_time = EmbeddingService.encode_batch(batch_texts)
            total_embed_time += embed_time

            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector.tolist(),
                    payload={
                        "text": text_chunk,
                        "chunk_index": start_idx + i,
                        "word_count": len(text_chunk.split()),
                    },
                )
                for i, (text_chunk, vector) in enumerate(zip(batch_texts, vectors))
            ]

            t0 = time.perf_counter()
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_upsert_time += time.perf_counter() - t0

        pipeline.extend(
            [
                step(
                    "embed",
                    "Turn snippets into meaning",
                    f"Converted {total_chunks} snippets into searchable fingerprints.",
                    total_embed_time * 1000,
                ),
                step(
                    "store",
                    "Saved into the search library",
                    "Each snippet is now ready to match against questions.",
                    total_upsert_time * 1000,
                ),
                step(
                    "ready",
                    "Ready to search",
                    "Ask a question or run a speed & accuracy test.",
                ),
            ]
        )

        total_time = total_embed_time + total_upsert_time
        return {
            "status": "success",
            "documents_received": len(documents),
            "total_vectors_ingested": total_chunks,
            "embedding_time_sec": round(total_embed_time, 4),
            "db_upsert_time_sec": round(total_upsert_time, 4),
            "throughput_vectors_per_sec": round(total_chunks / max(total_time, 1e-6), 2),
            "pipeline": pipeline,
        }
