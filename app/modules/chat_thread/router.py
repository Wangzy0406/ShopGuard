from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request

from app.modules.chat_thread.service import (
    delete_chat_thread,
    get_chat_history,
    list_chat_threads,
)

router = APIRouter(tags=["会话历史"])


@router.get("/threads")
async def threads(limit: int = Query(default=30, ge=1, le=100)):
    return await list_chat_threads(limit)


@router.get("/history/{thread}")
async def history(thread: UUID, request: Request):
    return await get_chat_history(request.app.state.graph, thread)


@router.delete("/threads/{thread}")
async def remove_thread(thread: UUID):
    deleted = await delete_chat_thread(str(thread))
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"deleted": True, "id": str(thread)}
