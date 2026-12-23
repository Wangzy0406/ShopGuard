"""ShopGuard 离线检索对照实验脚本：
基于 4 份真实 PDF 知识库与 46 道库内题（dataset_50.json 中除去 4 道拒答题），对比：
1. 不同检索策略：bm25 / dense / hybrid_rrf / hybrid_rerank
2. 不同 TopK：k=2, 3, 5
输出 Hit@1、Hit@K、MRR、关键词覆盖率、平均耗时（ms），并保存 CSV 报告到 evaluation/reports/。
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from app.core.config import settings
from app.infra.database import setup
from app.rag import pipeline
from app.rag.retriever import RetrievalMode, retriever

DATASET_PATH = settings.root / "evaluation" / "dataset_50.json"
REPORTS_DIR = settings.root / "evaluation" / "reports"


def export_csv_dataset():
    """同步生成一份 UTF-8-SIG 编码的 CSV 题库，方便直接用 Excel 打开核对。"""
    items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    csv_path = settings.root / "evaluation" / "售后评估题库.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "category",
                "topic",
                "user_input",
                "reference",
                "expected_doc",
                "expected_keywords",
            ],
        )
        writer.writeheader()
        for it in items:
            row = dict(it)
            row["expected_keywords"] = " | ".join(it.get("expected_keywords", []))
            writer.writerow(row)
    return items


def _is_hit(doc: dict, item: dict) -> bool:
    """判定检索到的父块是否命中目标条款：来源文档匹配，且至少命中大部分关键要点词。"""
    if item["expected_doc"] and doc.get("doc_name") != item["expected_doc"]:
        return False
    text = (doc.get("title", "") + "\n" + doc.get("content", "")).lower()
    kws = [k.lower() for k in item.get("expected_keywords", []) if k]
    if not kws:
        return True
    matched = sum(1 for k in kws if k in text)
    need = 1 if len(kws) <= 2 else max(2, (len(kws) + 1) // 2)
    return matched >= need


def eval_one_setting(items: list[dict], mode: RetrievalMode, k: int) -> dict:
    hit1 = 0
    hitk = 0
    mrr_sum = 0.0
    kw_recall_sum = 0.0
    latencies: list[float] = []
    actual_modes: set[str] = set()

    for item in items:
        t0 = perf_counter()
        docs = retriever.retrieve(item["user_input"], k=k, fetch_k=10, mode=mode)
        latencies.append((perf_counter() - t0) * 1000.0)
        for d in docs:
            actual_modes.add(d.get("mode", mode))

        rank_found = None
        for idx, d in enumerate(docs, start=1):
            if _is_hit(d, item):
                rank_found = idx
                break
        if rank_found == 1:
            hit1 += 1
        if rank_found is not None:
            hitk += 1
            mrr_sum += 1.0 / rank_found

        joined = "\n".join(d.get("content", "") for d in docs).lower()
        kws = [kw.lower() for kw in item.get("expected_keywords", []) if kw]
        if kws:
            kw_recall_sum += sum(1 for kw in kws if kw in joined) / len(kws)

    n = len(items)
    return {
        "requested_mode": mode,
        "actual_mode": ",".join(sorted(actual_modes)) or mode,
        "top_k": k,
        "cases": n,
        "hit_at_1": round(hit1 / n, 4),
        "hit_at_k": round(hitk / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "kw_recall": round(kw_recall_sum / n, 4),
        "avg_ms": round(sum(latencies) / n, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="ShopGuard RAG 检索对照实验")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
        choices=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
    )
    parser.add_argument("--ks", nargs="+", type=int, default=[3])
    parser.add_argument("--limit", type=int, default=0, help="仅测前 N 题（0 表示全部库内题）")
    args = parser.parse_args()

    setup()
    pipeline.initialize()
    all_items = export_csv_dataset()
    in_kb = [it for it in all_items if it.get("category") != "out_of_kb"]
    if args.limit > 0:
        in_kb = in_kb[: args.limit]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for k in args.ks:
        for mode in args.modes:
            res = eval_one_setting(in_kb, mode, k)
            rows.append(res)
            print(
                f"mode={res['requested_mode']:<13} (actual={res['actual_mode']:<13}) "
                f"k={k} | Hit@1={res['hit_at_1']:.2%} | Hit@{k}={res['hit_at_k']:.2%} | "
                f"MRR={res['mrr']:.4f} | KW={res['kw_recall']:.2%} | {res['avg_ms']}ms"
            )

    out_csv = REPORTS_DIR / "retrieval_benchmark.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n报告已写入: {out_csv}")


if __name__ == "__main__":
    main()
