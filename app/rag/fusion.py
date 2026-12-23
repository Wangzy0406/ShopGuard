RRF_K = 60


def rrf_fuse(*hit_lists: list[dict], top: int = 5) -> list[dict]:
    """Reciprocal Rank Fusion：多路结果按排名融合，同 id 的字段合并。

    - 每路结果按传入顺序视为排名（rank 从 1 起）
    - 同 id 出现在多路时：保留第一路的全部字段，并用后一路的非空字段补全
      （向量命中带 distance、BM25 命中带 bm25_score → 融合后两路分数并存）
    - 输出按融合分降序，附 score（RRF 融合分）
    """
    scores: dict[str, float] = {}
    merged: dict[str, dict] = {}
    for hits in hit_lists:
        for rank, h in enumerate(hits, start=1):
            hid = h["id"]
            scores[hid] = scores.get(hid, 0.0) + 1.0 / (RRF_K + rank)
            if hid in merged:
                # 补全缺失字段（vector 命中没有 bm25_score，反之亦然）
                merged[hid] = {
                    **merged[hid],
                    **{
                        kk: vv
                        for kk, vv in h.items()
                        if vv is not None and kk not in merged[hid]
                    },
                }
            else:
                merged[hid] = dict(h)
    ordered = sorted(merged.values(), key=lambda h: scores[h["id"]], reverse=True)
    for h in ordered:
        h["score"] = round(scores[h["id"]], 6)
    return ordered[:top]
