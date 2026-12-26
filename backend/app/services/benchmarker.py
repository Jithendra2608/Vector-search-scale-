import time

import numpy as np
from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.services.embedder import EmbeddingService
from app.services.pipeline import step


class BenchmarkService:
    def __init__(self, client: QdrantClient):
        self.client = client
        self.collection_name = settings.COLLECTION_NAME

    def configure_index(
        self,
        m: int = 16,
        ef_construct: int = 100,
        quantization: str = "none",
    ) -> dict:
        t0 = time.perf_counter()
        quant_config = models.Disabled.DISABLED
        mode = quantization.lower()

        if mode == "sq8":
            quant_config = models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True,
                )
            )
        elif mode == "bq":
            quant_config = models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(always_ram=True)
            )
        elif mode != "none":
            raise ValueError("Unknown memory mode. Use full, compact, or tiny.")

        self.client.update_collection(
            collection_name=self.collection_name,
            hnsw_config=models.HnswConfigDiff(
                m=m,
                ef_construct=ef_construct,
                full_scan_threshold=10,
            ),
            quantization_config=quant_config,
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10),
        )

        deadline = time.time() + settings.INDEX_READY_TIMEOUT_SEC
        while True:
            info = self.client.get_collection(self.collection_name)
            if info.status == models.CollectionStatus.GREEN:
                break
            if time.time() >= deadline:
                raise TimeoutError(
                    "The search map took too long to rebuild. Try fewer documents or simpler settings."
                )
            time.sleep(0.2)

        rebuild_time = time.perf_counter() - t0
        return {
            "status": "ready",
            "m": m,
            "ef_construct": ef_construct,
            "quantization": quantization,
            "index_rebuild_time_sec": round(rebuild_time, 4),
        }

    def estimate_memory_bytes(self, points_count: int, m: int, quantization: str) -> dict:
        dim = settings.VECTOR_DIMENSION
        raw_vector_bytes = points_count * dim * 4
        mode = quantization.lower()

        if mode == "sq8":
            active_vector_bytes = points_count * dim * 1
        elif mode == "bq":
            active_vector_bytes = points_count * (dim // 8)
        else:
            active_vector_bytes = raw_vector_bytes

        hnsw_graph_bytes = points_count * (m * 2 * 4 + 16)
        total_active_ram_bytes = active_vector_bytes + hnsw_graph_bytes

        return {
            "points_count": points_count,
            "active_vector_kb": round(active_vector_bytes / 1024, 2),
            "hnsw_graph_kb": round(hnsw_graph_bytes / 1024, 2),
            "total_active_ram_kb": round(total_active_ram_bytes / 1024, 2),
            "compression_ratio": round(raw_vector_bytes / max(active_vector_bytes, 1), 2),
        }

    def run_benchmark_suite(
        self,
        query_texts: list[str],
        top_k: int = 10,
        ef_search_list: list[int] | None = None,
        m: int = 16,
        ef_construct: int = 100,
        quantization: str = "none",
    ) -> dict:
        if ef_search_list is None:
            ef_search_list = [16, 32, 64, 128]
        if not ef_search_list:
            raise ValueError("Provide at least one search thoroughness value.")

        cleaned_queries = [q.strip() for q in query_texts if q and q.strip()]
        if not cleaned_queries:
            raise ValueError("Need at least one test question.")

        pipeline = [
            step(
                "configure",
                "Applied your settings",
                "Updating the search map and memory mode.",
            )
        ]

        t_index = time.perf_counter()
        index_meta = self.configure_index(m=m, ef_construct=ef_construct, quantization=quantization)
        pipeline.append(
            step(
                "rebuild",
                "Rebuilt the search map",
                "The library is ready for timed lookups.",
                (time.perf_counter() - t_index) * 1000,
            )
        )

        col_info = self.client.get_collection(self.collection_name)
        points_count = col_info.points_count or 0
        if points_count == 0:
            raise ValueError("The library is empty. Add documents before running a test.")

        effective_k = min(top_k, points_count)

        t_embed = time.perf_counter()
        query_vectors, _ = EmbeddingService.encode_batch(cleaned_queries)
        pipeline.append(
            step(
                "questions",
                "Prepared test questions",
                f"{len(cleaned_queries)} questions converted into meaning.",
                (time.perf_counter() - t_embed) * 1000,
            )
        )

        t_truth = time.perf_counter()
        ground_truth_ids: list[set[str]] = []
        for q_vec in query_vectors:
            exact_res = self.client.query_points(
                collection_name=self.collection_name,
                query=q_vec.tolist(),
                limit=effective_k,
                search_params=models.SearchParams(exact=True),
            ).points
            ground_truth_ids.append({str(pt.id) for pt in exact_res})
        pipeline.append(
            step(
                "truth",
                "Found the exact answers",
                "Used a careful full scan so we can score later shortcuts.",
                (time.perf_counter() - t_truth) * 1000,
            )
        )

        sweep_results = []
        use_quantization = quantization.lower() in ("sq8", "bq")
        t_sweep = time.perf_counter()

        for ef in sorted(set(ef_search_list)):
            latencies_ms = []
            recalls = []
            search_params = models.SearchParams(
                hnsw_ef=ef,
                exact=False,
                quantization=models.QuantizationSearchParams(
                    ignore=not use_quantization,
                    rescore=False,
                ),
            )

            for idx, q_vec in enumerate(query_vectors):
                t_start = time.perf_counter()
                approx_res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=q_vec.tolist(),
                    limit=effective_k,
                    search_params=search_params,
                ).points
                latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

                approx_ids = {str(pt.id) for pt in approx_res}
                true_ids = ground_truth_ids[idx]
                recall = len(true_ids.intersection(approx_ids)) / len(true_ids) if true_ids else 1.0
                recalls.append(recall)

            lat_array = np.array(latencies_ms)
            total_time_sec = float(np.sum(lat_array)) / 1000.0
            sweep_results.append(
                {
                    "ef_search": ef,
                    "mean_recall": round(float(np.mean(recalls)), 4),
                    "mean_latency_ms": round(float(np.mean(lat_array)), 3),
                    "p50_latency_ms": round(float(np.percentile(lat_array, 50)), 3),
                    "p95_latency_ms": round(float(np.percentile(lat_array, 95)), 3),
                    "p99_latency_ms": round(float(np.percentile(lat_array, 99)), 3),
                    "qps": round(len(query_vectors) / max(total_time_sec, 1e-6), 2),
                }
            )

        pipeline.extend(
            [
                step(
                    "sweep",
                    "Measured speed vs accuracy",
                    f"Tried {len(sweep_results)} thoroughness levels.",
                    (time.perf_counter() - t_sweep) * 1000,
                ),
                step(
                    "report",
                    "Ready to explore results",
                    "See how often the right matches appear, and how long searches take.",
                ),
            ]
        )

        memory_stats = self.estimate_memory_bytes(points_count, m=m, quantization=quantization)
        return {
            "configuration": index_meta,
            "memory_footprint": memory_stats,
            "num_queries": len(cleaned_queries),
            "top_k": effective_k,
            "pareto_sweep": sweep_results,
            "pipeline": pipeline,
        }
