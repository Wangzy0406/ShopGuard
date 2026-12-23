from uuid import UUID

from fastapi import APIRouter, Request

from app.modules.chat_thread.service import get_chat_history

router = APIRouter(tags=["会话历史"])


@router.get("/history/{thread}")
async def history(thread: UUID, request: Request):
    return await get_chat_history(request.app.state.graph, thread)
