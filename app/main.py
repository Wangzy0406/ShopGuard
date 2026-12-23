import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.agents.orchestrator import create_graph
from app.core.config import settings
from app.infra.checkpointer import checkpoint_pool, init_checkpointer
from app.infra.database import setup
from app.infra.lock import session_locks
from app.infra.mcp_client import open_tools
from app.infra.notify import deliver
from app.modules.chat.router import router as chat_router
from app.modules.chat_thread.router import router as thread_router
from app.modules.chat_thread.service import sync_legacy_threads
from app.modules.order.router import router as order_router
from app.rag import pipeline as rag


async def prepare():
    try:
        await asyncio.to_thread(rag.initialize)
    except Exception:
        logging.exception("知识库预热失败，下次查询时重试")


@asynccontextmanager
async def lifespan(app):
    setup()
    async with checkpoint_pool() as pool:
        saver = await init_checkpointer(pool)
        async with open_tools() as tools:
            app.state.graph = create_graph(saver, tools)
            try:
                await sync_legacy_threads(app.state.graph)
            except Exception:
                logging.warning("历史会话同步失败，跳过", exc_info=True)
            worker = asyncio.create_task(deliver(pool))
            warm = asyncio.create_task(prepare())
            try:
                yield
            finally:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
                await warm
                await session_locks.close()
                if rag.client:
                    rag.client.close()


app = FastAPI(title="ShopGuard 智能电商售后多智能体平台", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(thread_router)
app.include_router(order_router)


@app.get("/")
def home():
    return FileResponse(settings.root / "frontend/index.html")


@app.get("/health")
def health():
    return {
        "api": "ok",
        "llm_provider": settings.llm_provider,
        "chat_model": settings.chat_model if settings.llm_provider == "dashscope" else settings.ollama_chat_model,
        "rerank": settings.enable_rerank,
        "knowledge": rag.client is not None,
        "collection": rag.collection_name,
    }
