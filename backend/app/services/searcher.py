import time

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.services.embedder import EmbeddingService
from app.services.pipeline import step


class SearchService:
    def __init__(self, client: QdrantClient):
        self.client = client
        self.collection_name = settings.COLLECTION_NAME

    def search(self, query: str, top_k: int = 5) -> dict:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Type a question first.")

        if not self.client.collection_exists(self.collection_name):
            raise ValueError("The library is empty. Add documents first.")

        info = self.client.get_collection(self.collection_name)
        points_count = info.points_count or 0
        if points_count == 0:
            raise ValueError("The library is empty. Add documents first.")

        effective_k = min(top_k, points_count)
        pipeline = [step("read", "Read your question", cleaned[:180])]

        t_embed = time.perf_counter()
        vectors, _ = EmbeddingService.encode_batch([cleaned])
        pipeline.append(
            step(
                "embed",
                "Turned the question into meaning",
                "Compared the idea behind your words, not just matching keywords.",
                (time.perf_counter() - t_embed) * 1000,
            )
        )

        t_search = time.perf_counter()
        hits = self.client.query_points(
            collection_name=self.collection_name,
            query=vectors[0].tolist(),
            limit=effective_k,
            search_params=models.SearchParams(hnsw_ef=64, exact=False),
        ).points
        pipeline.append(
            step(
                "hunt",
                "Looked through the library",
                f"Scanned {points_count:,} snippets for close matches.",
                (time.perf_counter() - t_search) * 1000,
            )
        )

        results = []
        for rank, point in enumerate(hits, start=1):
            payload = point.payload or {}
            score = float(point.score or 0)
            results.append(
                {
                    "rank": rank,
                    "score": round(score, 4),
                    "match_pct": round(max(0.0, min(score, 1.0)) * 100, 1),
                    "text": str(payload.get("text", "")),
                    "word_count": payload.get("word_count"),
                }
            )

        pipeline.append(
            step(
                "rank",
                "Ranked the closest snippets",
                f"Showing {len(results)} match{'es' if len(results) != 1 else ''}.",
            )
        )

        return {
            "query": cleaned,
            "top_k": effective_k,
            "results": results,
            "pipeline": pipeline,
        }
