import asyncio
import logging
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage

from app.common.session import config
from app.core.config import settings
from app.infra.checkpointer import aget_state_retry
from app.modules.chat_thread import repository as repo

logger = logging.getLogger("uvicorn.error")


async def get_chat_history(graph, thread: str) -> list[dict]:
    """返回可展示的人机历史对话，过滤内部工具消息；若当前有待确认工单草稿则一并返回。"""
    state = await aget_state_retry(graph, config(thread))
    items: list[dict] = []
    for m in state.values.get("messages", []):
        if isinstance(m, HumanMessage) and m.text.strip():
            items.append({"role": "human", "text": m.text})
        elif isinstance(m, AIMessage):
            if getattr(m, "tool_calls", None):
                continue
            if m.text.strip():
                items.append({"role": "ai", "text": m.text})

    # 若当前线程停留在 interrupt 确认节点，补上待确认草稿便于刷新页面后继续操作
    for task in getattr(state, "tasks", None) or ():
        for intr in getattr(task, "interrupts", None) or ():
            val = getattr(intr, "value", None)
            if isinstance(val, dict) and val.get("message"):
                items.append({"role": "ai", "text": val["message"], "interrupt": val})
    return items


async def list_chat_threads(limit: int = 30) -> list[dict]:
    return await asyncio.to_thread(repo.list_threads, limit)


async def delete_chat_thread(thread: str) -> bool:
    return await asyncio.to_thread(repo.delete_thread, str(thread))


async def sync_legacy_threads(graph, limit: int = 30) -> int:
    """将历史 Checkpointer 中已存在的会话回填到 chat_threads，便于前端列表展示。"""
    existing = {t["id"] for t in await asyncio.to_thread(repo.list_threads, max(limit * 2, 100))}
    prefix = f"buyer-{settings.buyer}:"
    legacy_rows = await asyncio.to_thread(repo.list_checkpoint_threads, limit)
    added = 0
    for row in legacy_rows:
        scoped = row.get("thread_id", "")
        if not scoped.startswith(prefix):
            continue
        raw_id = scoped[len(prefix) :]
        if raw_id in existing:
            continue
        try:
            UUID(raw_id)
            snap = await aget_state_retry(graph, config(raw_id))
            first_text = ""
            for m in snap.values.get("messages", []):
                if isinstance(m, HumanMessage) and m.text.strip():
                    first_text = m.text.strip()
                    break
            if not first_text:
                continue
            await asyncio.to_thread(repo.insert_legacy_thread, raw_id, first_text, row.get("last_ts"))
            added += 1
        except Exception:
            logger.warning("回填历史会话失败: %s", raw_id, exc_info=True)
    return added
