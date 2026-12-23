"""ShopGuard 多路混合检索与父块回查：
支持 4 种检索模式以便做离线对照实验：
- bm25: 纯稀疏关键词检索
- dense: 纯稠密向量检索
- hybrid_rrf: 稠密 + BM25 双路召回 + RRF 排名融合
- hybrid_rerank: 稠密 + BM25 双路召回 + Cross-Encoder 模型重排（失败自动降级到 RRF）
"""

import logging
from typing import Literal

from pymilvus import AnnSearchRequest, Function, FunctionType

from app.core.config import settings
from app.rag import pipeline
from app.rag.fusion import rrf_fuse
from app.rag.repository import parent_repo

logger = logging.getLogger("uvicorn.error")

RetrievalMode = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]


def _build_filter(category: str | None) -> str:
    if not category:
        return ""
    safe = category.replace('"', "").strip()
    return f'category == "{safe}"' if safe else ""


def _create_cross_encoder_ranker(query: str) -> Function:
    """Milvus 服务端 Cross-Encoder 重排函数（复用本机 hm-milvus 配置的阿里云百炼重排）。"""
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["content"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": settings.rerank_provider,
            "model_name": settings.rerank_model,
            "queries": [query],
            "max_client_batch_size": 5,
        },
    )


class ParentChunkRetriever:
    """父子分块混合检索器：子块召回与重排在 Milvus 完成，完整父块从 PostgreSQL 按序回查。"""

    def retrieve(
        self,
        query: str,
        *,
        k: int = 3,
        fetch_k: int = 10,
        mode: RetrievalMode | None = None,
        category: str | None = None,
    ) -> list[dict]:
        pipeline.initialize()
        client = pipeline.client
        name = pipeline.collection_name
        expr = _build_filter(category)
        active_mode: RetrievalMode = mode or (
            "hybrid_rerank" if settings.enable_rerank else "hybrid_rrf"
        )

        def single_search(field: str, data) -> list[dict]:
            res = client.search(
                collection_name=name,
                data=[data],
                anns_field=field,
                limit=fetch_k,
                filter=expr,
                output_fields=["parent_id", "doc_name", "category", "title"],
                consistency_level="Strong",
                timeout=15,
            )[0]
            return [
                {
                    "id": h["id"],
                    "parent_id": h["entity"]["parent_id"],
                    "score": float(h.get("distance", 0.0)),
                }
                for h in res
            ]

        hits: list[dict] = []
        used_mode = active_mode

        if active_mode == "bm25":
            hits = single_search("sparse", query)
        elif active_mode == "dense":
            q_vec = pipeline.embed([query])[0]
            hits = single_search("dense", q_vec)
        elif active_mode == "hybrid_rrf":
            q_vec = pipeline.embed([query])[0]
            dense_hits = single_search("dense", q_vec)
            sparse_hits = single_search("sparse", query)
            hits = rrf_fuse(dense_hits, sparse_hits, top=fetch_k * 2)
        else:
            # hybrid_rerank: 双路 AnnSearchRequest + Milvus Cross-Encoder 重排
            q_vec = pipeline.embed([query])[0]
            try:
                dense_req = AnnSearchRequest(
                    data=[q_vec],
                    anns_field="dense",
                    param={"metric_type": "COSINE"},
                    limit=fetch_k,
                    expr=expr or None,
                )
                sparse_req = AnnSearchRequest(
                    data=[query],
                    anns_field="sparse",
                    param={"metric_type": "BM25"},
                    limit=fetch_k,
                    expr=expr or None,
                )
                res = client.hybrid_search(
                    collection_name=name,
                    reqs=[dense_req, sparse_req],
                    ranker=_create_cross_encoder_ranker(query),
                    limit=max(k * 2, 6),
                    output_fields=["parent_id", "doc_name", "category", "title"],
                    consistency_level="Strong",
                    timeout=30,
                )[0]
                hits = [
                    {
                        "id": h["id"],
                        "parent_id": h["entity"]["parent_id"],
                        "score": float(h.get("distance", 0.0)),
                    }
                    for h in res
                ]
            except Exception as exc:
                logger.warning("Cross-Encoder 重排不可用，自动降级为 RRF 融合: %s", exc)
                used_mode = "hybrid_rrf"
                dense_hits = single_search("dense", q_vec)
                sparse_hits = single_search("sparse", query)
                hits = rrf_fuse(dense_hits, sparse_hits, top=fetch_k * 2)

        # 子块映射到父块 ID，去重并保留重排/融合后的相关性顺序
        parent_ids: list[str] = []
        parent_scores: dict[str, float] = {}
        for h in hits:
            pid = h["parent_id"]
            if pid not in parent_scores:
                parent_ids.append(pid)
                parent_scores[pid] = h.get("score", 0.0)
            if len(parent_ids) >= k:
                break

        parents = parent_repo.query_by_ids(parent_ids)
        for p in parents:
            p["score"] = round(parent_scores.get(p["id"], 0.0), 6)
            p["mode"] = used_mode
        return parents


retriever = ParentChunkRetriever()


def search(
    query: str,
    *,
    k: int = 3,
    mode: RetrievalMode | None = None,
    category: str | None = None,
) -> list[dict]:
    return retriever.retrieve(query, k=k, mode=mode, category=category)
