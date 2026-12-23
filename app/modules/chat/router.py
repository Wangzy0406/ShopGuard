from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.modules.chat.schemas import Ask
from app.modules.chat.service import chat_stream

router = APIRouter(tags=["聊天"])


@router.post("/chat")
async def chat(body: Ask, request: Request):
    return StreamingResponse(
        chat_stream(request.app.state.graph, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
