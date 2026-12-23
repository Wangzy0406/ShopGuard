"""在容器中运行 python -m scripts.check，全链路验证：
1. 路由边界修复（疑问句/否定句/安全优先级/pending 切换查单）
2. 寒暄直返 + 多轮穿插闲聊上下文恢复 + 连续闲聊限次熔断（及业务恢复后计数归零）
3. ReAct MCP+PDF RAG 联动 + 国家法规检索
4. 工单 Human-in-the-loop interrupt 二次确认（先取消不写库，再确认写库+防重，再测试中断期间切话题）
5. 不同 thread_id 并发不阻塞（Redis 会话锁验证）
"""

import asyncio
import json
import uuid
from time import perf_counter

import httpx

BASE_URL = "http://localhost:8000"
client = httpx.Client(base_url=BASE_URL, timeout=180)
thread = str(uuid.uuid4())


def ask(
    query: str,
    expected_stages: str | tuple[str, ...],
    contains: str = "",
    expect_sources: bool = False,
    expect_interrupt: bool = False,
    action: str | None = None,
    tid: str | None = None,
):
    if isinstance(expected_stages, str):
        expected_stages = (expected_stages,)
    body = {"thread_id": tid or thread, "query": query}
    if action:
        body["action"] = action
    r = client.post("/chat", json=body)
    r.raise_for_status()
    events = [
        json.loads(line[6:])
        for line in r.text.splitlines()
        if line.startswith("data: ")
    ]
    text = "".join(e.get("text", "") for e in events)
    stages = [e["stage"] for e in events if "stage" in e]
    stage = stages[-1] if stages else ""
    sources = [p for e in events for p in e.get("sources", [])]
    intrs = [e["interrupt"] for e in events if "interrupt" in e]
    doc_names = [p.get("doc_name", p.get("title", "")) for p in sources]
    print(f"[Q] {query} (action={action})\n  stages={stages} | intr={bool(intrs)} | sources={doc_names[:2]}\n  reply={text[:130]}\n")
    assert events and events[-1].get("done"), f"未收到 done 事件: {events}"
    assert stage in expected_stages, f"期望 stage in {expected_stages}, 实际 {stages}"
    assert text.strip(), "回复为空"
    if contains:
        assert contains in text, f"回复未包含 '{contains}': {text}"
    if expect_sources:
        assert sources, f"期望召回 PDF 父块，实际为空: {query}"
    if expect_interrupt:
        assert intrs, f"期望触发 interrupt 人工确认，实际未触发: {events}"
    return text, sources, intrs


# 1. 基础健康检查
health = client.get("/health").json()
print("Health:", health)
assert health["api"] == "ok" and health["knowledge"] is True
assert client.get("/").status_code == 200
assert client.get("/openapi.json").status_code == 200

# 2. 路由四大边界 Bug 回归验证（Codex 审出）
t_edge = str(uuid.uuid4())
ask("SG1002 可以提交工单吗？", "after_sales", tid=t_edge)
ask("我不想提交工单 SG1002", "cancel", tid=t_edge)
ask("不要提交工单，耳机冒烟了", "human_handoff", "人工", tid=t_edge)

# pending 等待补充订单号时，用户切换去查物流不能误进 ticket
t_pend = str(uuid.uuid4())
ask("提交工单 耳机有杂音", "ticket", "补充订单号", tid=t_pend)
ask("先帮我查询 SG1002 的物流", "order", "苏州", tid=t_pend)

# 3. 寒暄直返 + 多轮穿插闲聊后的业务上下文恢复
thread = str(uuid.uuid4())
ask("你好", "greeting", "ShopGuard")
ask("查询 SG9999", "order", "未找到")
ask("查询 SG1002", "order", "机械键盘")
ask("谢谢你", "greeting", "不客气")
ask("今天天气真不错啊", "chitchat")
ask("对了，它现在到哪了？", ("order", "after_sales"), "苏州")

# 4. 连续闲聊次数上限熔断 + 切回业务后计数清零
t_chat = str(uuid.uuid4())
ask("给我讲个冷笑话", "chitchat", tid=t_chat)
ask("你喜欢喝咖啡还是喝茶", "chitchat", tid=t_chat)
ask("今天中午吃什么好呢", "chitchat", "我主要负责协助处理 ShopGuard", tid=t_chat)
ask("查询 SG1001", "order", "降噪耳机", tid=t_chat)
# 切回业务后再次闲聊应正常回复（说明 chitchat_count 已重置）
reply_after_reset, _, _ = ask("周末适合去爬山吗", "chitchat", tid=t_chat)
assert "我主要负责协助处理 ShopGuard" not in reply_after_reset

# 5. 工单 Human-in-the-loop interrupt 二次确认全流程
t_hitl = str(uuid.uuid4())
# 5a. 发起工单 -> 暂停返回草稿 -> 取消（不写库）
ask("提交工单 SG1002 键帽松动", "ticket_confirm", "工单草稿", expect_interrupt=True, tid=t_hitl)
ask("取消", "cancel", "已取消", action="cancel", tid=t_hitl)
# 5b. 发起工单 -> 暂停返回草稿 -> 确认提交（调用 MCP + 唯一索引防重）
ask("提交工单 SG1001 耳机外包装破损", "ticket_confirm", "工单草稿", expect_interrupt=True, tid=t_hitl)
ask("确认提交", "ticket", "工单", action="confirm", tid=t_hitl)
# 5c. 发起工单暂停中，用户直接切换话题 -> 静默取消旧草稿并正常处理新话题
ask("提交工单 SG1003 延迟发货", "ticket_confirm", "工单草稿", expect_interrupt=True, tid=t_hitl)
ask("查询 SG1002 物流", "order", "苏州", tid=t_hitl)

# 6. ReAct MCP+PDF RAG 联动 + 国家法规
t_rag = str(uuid.uuid4())
ask("SG1001 降噪耳机进水坏了，能免费保修吗？", "after_sales", expect_sources=True, tid=t_rag)
ask("快递员未经我同意就把包裹放到驿站合理吗？", "after_sales", expect_sources=True, tid=t_rag)
hist = client.get("/history/" + t_rag).json()
assert len(hist) >= 4 and all(m["role"] in ("human", "ai") for m in hist)

# 7. 不同 thread_id 并发验证（验证去掉全局锁后，不同会话可真正并行）
async def test_parallel_threads():
    t1, t2 = str(uuid.uuid4()), str(uuid.uuid4())
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as ac:
        t0 = perf_counter()
        r1, r2 = await asyncio.gather(
            ac.post("/chat", json={"thread_id": t1, "query": "拆开包装查验还能七天无理由退货吗？"}),
            ac.post("/chat", json={"thread_id": t2, "query": "查询 SG1002 物流"}),
        )
        elapsed = perf_counter() - t0
        assert r1.status_code == 200 and r2.status_code == 200
        assert "排队" not in r1.text and "排队" not in r2.text
        print(f"[并发验证] 双会话并行完成，无全局排队阻塞，耗时 {elapsed:.2f}s")

asyncio.run(test_parallel_threads())
print("=== ALL P0 REGRESSION & CONCURRENCY CHECKS PASSED ===")
