"""ShopGuard 流式对话服务（P0 精修版）：
- 基于 thread_id 的 Redis 分布式锁（同会话串行，不同会话完全并行）；
- 完整支持 LangGraph Human-in-the-loop (interrupt + Command(resume=...)) 工单二次确认。
"""

import asyncio
import json
import logging
import re
from time import monotonic

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.common.session import config
from app.core.config import settings
from app.infra.checkpointer import aget_state_retry
from app.infra.lock import session_locks
from app.modules.chat.schemas import Ask
from app.modules.chat_thread.repository import upsert_thread

logger = logging.getLogger("uvicorn.error")

CONFIRM_RE = re.compile(
    r"^(确认|确认提交|同意|确定|好的|好|是的|提交|提交吧|没问题|yes|ok|y)[！!。 ]*$",
    re.IGNORECASE,
)
CANCEL_RE = re.compile(
    r"^(取消|取消提交|不要|不用|放弃|算了|不提交|不要了|no|n|cancel)[！!。 ]*$",
    re.IGNORECASE,
)


def _has_pending_interrupt(snapshot) -> bool:
    for task in getattr(snapshot, "tasks", None) or ():
        if getattr(task, "interrupts", None):
            return True
    return False


async def chat_stream(graph, body: Ask):
    start = monotonic()
    thread_str = str(body.thread_id)
    tag = thread_str[:8]
    size = 0
    logger.info("[%s] 收到消息，长度 %d，action=%s", tag, len(body.query), body.action)
    try:
        if await session_locks.is_locked(thread_str):
            yield 'data: {"progress":"当前会话上一条消息仍在处理，正在排队…"}\n\n'

        async with session_locks.acquire(thread_str):
            try:
                await asyncio.to_thread(upsert_thread, thread_str, body.query)
            except Exception:
                logger.warning("[%s] 记录会话元数据失败", tag, exc_info=True)

            run_cfg = {
                **config(body.thread_id),
                "recursion_limit": settings.max_recursion_limit,
            }

            # 检查当前会话是否停留在 Human-in-the-loop interrupt 确认节点
            snap = await aget_state_retry(graph, run_cfg)
            payload = {"messages": [HumanMessage(content=body.query)]}

            if _has_pending_interrupt(snap):
                q = body.query.strip()
                if body.action == "confirm" or CONFIRM_RE.fullmatch(q):
                    logger.info("[%s] 恢复工单 interrupt：用户确认提交", tag)
                    payload = Command(resume={"approved": True})
                    yield 'data: {"progress":"已收到确认，正在提交工单…"}\n\n'
                elif body.action == "cancel" or CANCEL_RE.fullmatch(q):
                    logger.info("[%s] 恢复工单 interrupt：用户取消提交", tag)
                    payload = Command(resume={"approved": False})
                    yield 'data: {"progress":"正在取消工单草稿…"}\n\n'
                else:
                    # 用户未确认草稿而是发起了全新问题（如查物流或安全告警），先静默释放旧中断，再正常路由新问题
                    logger.info("[%s] 用户切换话题，先静默取消未确认工单草稿", tag)
                    await graph.ainvoke(
                        Command(resume={"approved": False, "silent": True}), run_cfg
                    )
                    yield 'data: {"progress":"正在识别问题意图…"}\n\n'
            else:
                logger.info("[%s] 开始意图识别", tag)
                yield 'data: {"progress":"正在识别问题意图…"}\n\n'

            async for _, mode, chunk in graph.astream(
                payload,
                run_cfg,
                stream_mode=["custom", "updates"],
                subgraphs=True,
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    stage = chunk.get("stage") or chunk.get("progress")
                    if stage:
                        logger.info("[%s] %.2fs %s", tag, monotonic() - start, stage)
                    if "sources" in chunk:
                        logger.info("[%s] 召回 %d 个父块条款", tag, len(chunk["sources"]))
                    if chunk.get("text"):
                        if not size:
                            logger.info("[%s] 首段回复耗时 %.2fs", tag, monotonic() - start)
                        size += len(chunk["text"])
                    yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"

                elif mode == "updates" and isinstance(chunk, dict) and "__interrupt__" in chunk:
                    intrs = chunk["__interrupt__"]
                    for intr in intrs:
                        val = getattr(intr, "value", intr)
                        if isinstance(val, dict):
                            msg = val.get("message", "请确认是否继续执行操作。")
                            logger.info("[%s] 触发工单人工确认 interrupt: %s", tag, val.get("order_id"))
                            yield "data: " + json.dumps({"stage": "ticket_confirm"}, ensure_ascii=False) + "\n\n"
                            yield "data: " + json.dumps({"text": msg}, ensure_ascii=False) + "\n\n"
                            yield "data: " + json.dumps({"interrupt": val}, ensure_ascii=False) + "\n\n"
                            size += len(msg)

        logger.info("[%s] 完成，共 %d 字，耗时 %.2fs", tag, size, monotonic() - start)
        yield 'data: {"done":true}\n\n'
    except Exception:
        logger.exception("对话中断")
        yield 'data: {"error":"请求失败，请检查服务日志"}\n\n'
