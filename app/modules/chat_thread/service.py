from langchain_core.messages import AIMessage, HumanMessage

from app.common.session import config
from app.infra.checkpointer import aget_state_retry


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
