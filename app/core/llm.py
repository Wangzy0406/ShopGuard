import logging

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer

from app.core.config import settings

logger = logging.getLogger("uvicorn.error")


def create_chat_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.2,
    streaming: bool = True,
    timeout: float = 90.0,
) -> ChatOpenAI:
    """统一模型工厂：默认调用阿里云百炼 OpenAI 兼容接口，也可通过 LLM_PROVIDER=ollama 切换本地模型。"""

    provider = settings.llm_provider.strip().lower()
    if provider == "dashscope" and settings.dashscope_api_key:
        return ChatOpenAI(
            model=model_name or settings.chat_model,
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            temperature=temperature,
            streaming=streaming,
            timeout=timeout,
            extra_body={"enable_thinking": False},
        )

    # 降级或显式切换到本地 Ollama OpenAI 兼容端点
    return ChatOpenAI(
        model=settings.ollama_chat_model,
        api_key="ollama",
        base_url=settings.ollama.rstrip("/") + "/v1",
        temperature=temperature,
        streaming=streaming,
        timeout=max(timeout, 180.0),
        extra_body={
            "think": False,
            "keep_alive": "20m",
            "options": {"num_gpu": 0, "num_ctx": 4096},
        },
    )


def answer(text: str) -> dict:
    """立即向 SSE 流输出固定回复并返回状态增量。"""
    get_stream_writer()({"text": text})
    return {"messages": [AIMessage(content=text)]}


async def stream_model_reply(model: ChatOpenAI, messages: list, fallback: str) -> dict:
    """流式调用聊天模型，逐段将文本推送到前端 SSE 流。"""
    text = ""
    try:
        async for chunk in model.astream(messages):
            part = chunk.content if isinstance(chunk.content, str) else ""
            if part:
                text += part
                get_stream_writer()({"text": part})
    except Exception:
        logger.exception("模型流式生成异常")
        if text:
            extra = "（生成中断，请核对上方条款依据）"
            get_stream_writer()({"text": extra})
            text += extra
    return {"messages": [AIMessage(content=text)]} if text else answer(fallback)
