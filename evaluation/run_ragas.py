"""ShopGuard 官方 RAGAS (0.4.x) 自动化评估脚本：
基于官方 ragas 框架（ragas.llms.llm_factory + ragas.metrics.collections）计算 RAG 四大核心指标：
- ContextRecall（上下文召回率）
- ContextPrecision（上下文精确度）
- Faithfulness（忠实度）
- AnswerRelevancy（回答相关性，复用本地 Ollama 免费 Embedding）

支持两阶段复用：
1. 采集阶段：调用 ShopGuard 真实 Retriever 与 ChatModel，生成 ragas_answers_<mode>_k<k>.jsonl
2. 评分阶段：调用官方 ragas 指标逐题打分，输出 Excel 可直接打开的 ragas_scores_<mode>_k<k>.csv

运行示例（容器内）：
  docker compose exec -T app python -m evaluation.run_ragas --limit 5 --k 3 --mode hybrid_rerank
  docker compose exec -T app python -m evaluation.run_ragas --limit 0 --k 3 --mode hybrid_rerank  # 全部 46 道库内题
"""

import argparse
import asyncio
import csv
import json
import math
import os
from time import perf_counter

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from langchain_core.messages import HumanMessage, SystemMessage
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.core.config import settings
from app.core.llm import create_chat_model
from app.infra.database import setup
from app.rag import pipeline
from app.rag.retriever import RetrievalMode, retriever

DATASET_PATH = settings.root / "evaluation" / "dataset_50.json"
REPORTS_DIR = settings.root / "evaluation" / "reports"

GEN_SYSTEM = """
你是 ShopGuard 电商售后智能顾问。请严格依据提供的【检索条款】简明准确地回答用户问题。
要求：
1. 只能根据给出的条款回答，不要编造条款中未出现的金额、天数、税率或门店信息。
2. 如果检索条款中没有相关依据，请直接明确告知“当前知识库暂无相关条款依据，建议联系人工客服核实”。
""".strip()


class LocalOllamaRagasEmbedding(BaseRagasEmbedding):
    """适配官方 ragas BaseRagasEmbedding 接口，复用本地 Ollama 免费向量模型计算 AnswerRelevancy。"""

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return pipeline.embed([text])[0]

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return (await asyncio.to_thread(pipeline.embed, [text]))[0]

    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return pipeline.embed(texts)

    async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return await asyncio.to_thread(pipeline.embed, texts)


async def collect_answers(
    items: list[dict], k: int, mode: RetrievalMode, answers_path
) -> list[dict]:
    """阶段一：调用 ShopGuard 真实混合检索器和对话模型，收集 RAGAS 所需的四个核心字段。"""
    gen_model = create_chat_model(settings.chat_model, temperature=0.1, streaming=False)
    samples: list[dict] = []

    with answers_path.open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(items, start=1):
            q = item["user_input"]
            t0 = perf_counter()
            docs = await asyncio.to_thread(
                retriever.retrieve, q, k=k, fetch_k=10, mode=mode
            )
            retrieve_ms = round((perf_counter() - t0) * 1000.0, 1)

            retrieved_contexts = [
                f"{d['doc_name']}（第{d['page_start']}页）{' / '.join(d.get('section_path', []))}\n{d['content']}"
                for d in docs
            ]
            ctx_joined = "\n\n".join(
                f"[{i}] {c}" for i, c in enumerate(retrieved_contexts, start=1)
            )

            t1 = perf_counter()
            resp = await gen_model.ainvoke(
                [
                    SystemMessage(content=GEN_SYSTEM),
                    HumanMessage(
                        content=f"【检索条款】\n{ctx_joined}\n\n【用户问题】\n{q}"
                    ),
                ]
            )
            gen_ms = round((perf_counter() - t1) * 1000.0, 1)

            sample = {
                "case_id": item["case_id"],
                "category": item["category"],
                "topic": item["topic"],
                "mode": docs[0]["mode"] if docs else mode,
                "k": k,
                "user_input": q,
                "retrieved_contexts": retrieved_contexts,
                "response": resp.text.strip(),
                "reference": item["reference"],
                "retrieve_ms": retrieve_ms,
                "gen_ms": gen_ms,
            }
            samples.append(sample)
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"[采集 {idx:02d}/{len(items):02d}] {item['case_id']} | "
                f"召回 {len(retrieved_contexts)} 父块 ({retrieve_ms}ms) | 生成 {len(sample['response'])} 字 ({gen_ms}ms)",
                flush=True,
            )
    return samples


def _clean_score(val) -> float | None:
    try:
        f = float(val)
        return round(f, 4) if math.isfinite(f) else None
    except Exception:
        return None


async def score_with_official_ragas(
    samples: list[dict], mode: str, k: int, judge_model_name: str, concurrency: int = 3
) -> None:
    """阶段二：调用官方 ragas 0.4.x 指标进行自动化评分（支持并发加速与断点续评）。"""
    if settings.llm_provider.strip().lower() == "dashscope" and settings.dashscope_api_key:
        api_key = settings.dashscope_api_key
        base_url = settings.dashscope_base_url
        model_id = judge_model_name
        extra_kwargs = {"extra_body": {"enable_thinking": False}}
    else:
        api_key = "ollama"
        base_url = settings.ollama.rstrip("/") + "/v1"
        model_id = settings.ollama_chat_model
        extra_kwargs = {}

    print(
        f"\n启动官方 RAGAS 评测 | 裁判模型: {model_id} | Embedding: {settings.embed_model} | 并发: {concurrency}",
        flush=True,
    )

    embeddings = LocalOllamaRagasEmbedding()
    sem = asyncio.Semaphore(max(1, concurrency))
    out_csv = REPORTS_DIR / f"ragas_scores_{mode}_k{k}.csv"
    fieldnames = [
        "case_id",
        "category",
        "topic",
        "mode",
        "k",
        "status",
        "context_recall",
        "context_precision",
        "faithfulness",
        "answer_relevancy",
        "retrieve_ms",
        "gen_ms",
        "judge_model",
        "user_input",
        "response",
        "reference",
    ]

    async with AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=90,
        max_retries=2,
    ) as openai_client:
        judge_llm = llm_factory(
            model_id,
            provider="openai",
            client=openai_client,
            max_tokens=4096,
            **extra_kwargs,
        )

        m_recall = ContextRecall(llm=judge_llm)
        m_precision = ContextPrecision(llm=judge_llm)
        m_faith = Faithfulness(llm=judge_llm)
        m_relevancy = AnswerRelevancy(
            llm=judge_llm, embeddings=embeddings, strictness=2
        )

        async def safe_score(name: str, coro, errors: list[str]):
            try:
                res = await coro
                return _clean_score(res.value)
            except Exception as exc:
                errors.append(f"{name}:{type(exc).__name__}")
                print(f"[指标异常] {name}: {exc}", flush=True)
                return None

        async def eval_one(idx: int, s: dict) -> dict:
            async with sem:
                errors: list[str] = []
                recall_v, prec_v, faith_v, rel_v = await asyncio.gather(
                    safe_score(
                        "recall",
                        m_recall.ascore(
                            user_input=s["user_input"],
                            retrieved_contexts=s["retrieved_contexts"],
                            reference=s["reference"],
                        ),
                        errors,
                    ),
                    safe_score(
                        "precision",
                        m_precision.ascore(
                            user_input=s["user_input"],
                            retrieved_contexts=s["retrieved_contexts"],
                            reference=s["reference"],
                        ),
                        errors,
                    ),
                    safe_score(
                        "faithfulness",
                        m_faith.ascore(
                            user_input=s["user_input"],
                            retrieved_contexts=s["retrieved_contexts"],
                            response=s["response"],
                        ),
                        errors,
                    ),
                    safe_score(
                        "relevancy",
                        m_relevancy.ascore(
                            user_input=s["user_input"],
                            response=s["response"],
                        ),
                        errors,
                    ),
                )
                status = "ok" if not errors else ";".join(errors)
                row = {
                    "case_id": s["case_id"],
                    "category": s["category"],
                    "topic": s["topic"],
                    "mode": s["mode"],
                    "k": s["k"],
                    "status": status,
                    "context_recall": recall_v,
                    "context_precision": prec_v,
                    "faithfulness": faith_v,
                    "answer_relevancy": rel_v,
                    "retrieve_ms": s["retrieve_ms"],
                    "gen_ms": s["gen_ms"],
                    "judge_model": model_id,
                    "user_input": s["user_input"],
                    "response": s["response"],
                    "reference": s["reference"],
                }
                print(
                    f"[RAGAS {idx:02d}/{len(samples):02d}] {s['case_id']} ({status}) | "
                    f"Recall={recall_v} | Prec={prec_v} | Faith={faith_v} | Rel={rel_v}",
                    flush=True,
                )
                return row

        rows = await asyncio.gather(
            *(eval_one(i, s) for i, s in enumerate(samples, start=1))
        )

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    def avg(field: str):
        vals = [r[field] for r in rows if r[field] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "framework": "ragas-official",
        "mode": mode,
        "k": k,
        "samples": len(rows),
        "ok_samples": sum(1 for r in rows if r["status"] == "ok"),
        "avg_context_recall": avg("context_recall"),
        "avg_context_precision": avg("context_precision"),
        "avg_faithfulness": avg("faithfulness"),
        "avg_answer_relevancy": avg("answer_relevancy"),
        "avg_retrieve_ms": avg("retrieve_ms"),
        "avg_gen_ms": avg("gen_ms"),
    }
    print("\n=== 官方 RAGAS 汇总指标 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"明细 CSV 已保存: {out_csv}")


async def run(args):
    setup()
    pipeline.initialize()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    answers_path = REPORTS_DIR / f"ragas_answers_{args.mode}_k{args.k}.jsonl"

    if args.skip_collect and answers_path.exists():
        samples = [
            json.loads(line)
            for line in answers_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit > 0:
            samples = samples[: args.limit]
        print(f"复用已有采集文件 {answers_path}（共 {len(samples)} 题）")
    else:
        items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        if not args.include_ook:
            items = [it for it in items if it.get("category") != "out_of_kb"]
        if args.limit > 0:
            items = items[: args.limit]
        samples = await collect_answers(items, args.k, args.mode, answers_path)

    judge_model = args.judge_model or os.getenv("RAGAS_JUDGE_MODEL") or settings.intent_model
    await score_with_official_ragas(
        samples, args.mode, args.k, judge_model, concurrency=args.concurrency
    )


def main():
    parser = argparse.ArgumentParser(description="ShopGuard 官方 RAGAS 自动化评估")
    parser.add_argument("--limit", type=int, default=5, help="评测题目数（0 表示全部）")
    parser.add_argument("--k", type=int, default=3, help="召回父块数量")
    parser.add_argument(
        "--mode",
        default="hybrid_rerank",
        choices=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
    )
    parser.add_argument("--judge-model", default="", help="指定裁判模型（默认读取 INTENT_MODEL）")
    parser.add_argument("--concurrency", type=int, default=3, help="RAGAS 评分并发数")
    parser.add_argument("--include-ook", action="store_true", help="包含知识库外拒答题")
    parser.add_argument("--skip-collect", action="store_true", help="跳过采集直接对已有 jsonl 重新打分")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
