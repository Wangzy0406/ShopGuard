from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """ShopGuard 全局配置，支持通过 .env 一键切换阿里云百炼与本地 Ollama。"""

    model_config = SettingsConfigDict(
        env_file=(APP_ROOT / ".env",),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    root: Path = APP_ROOT
    dsn: str = Field(alias="DSN", default="postgresql://shopguard:shopguard@db/shopguard")
    buyer: int = 1

    # 对话模型提供方: dashscope | ollama
    llm_provider: str = Field(alias="LLM_PROVIDER", default="dashscope")
    dashscope_api_key: str = Field(alias="DASHSCOPE_API_KEY", default="", repr=False)
    dashscope_base_url: str = Field(
        alias="DASHSCOPE_BASE_URL",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    chat_model: str = Field(alias="CHAT_MODEL", default="qwen4-max")
    intent_model: str = Field(alias="INTENT_MODEL", default="qwen3.7-plus")
    chitchat_model: str = Field(alias="CHITCHAT_MODEL", default="qwen3.8-max")

    # 本地 Ollama (默认承担本地免费 Embedding，也可切换为对话推理引擎)
    ollama: str = Field(alias="OLLAMA", default="http://host.docker.internal:11434")
    ollama_chat_model: str = Field(alias="OLLAMA_CHAT_MODEL", default="qwen3.5:0.8b")
    embed_model: str = Field(alias="EMBED_MODEL", default="qwen3-embedding:0.6b")
    embed_dimensions: int = Field(alias="EMBED_DIMENSIONS", default=1024, gt=0)

    # Milvus 与 Cross-Encoder 重排序
    milvus: str = Field(alias="MILVUS", default="http://milvus:19530")
    enable_rerank: bool = Field(alias="ENABLE_RERANK", default=True)
    rerank_provider: str = Field(alias="RERANK_PROVIDER", default="ali")
    rerank_model: str = Field(alias="RERANK_MODEL", default="qwen3-vl-rerank")

    # 多智能体运行保护参数
    max_chitchat_count: int = Field(alias="MAX_CHITCHAT_COUNT", default=2, ge=1)
    max_recursion_limit: int = Field(alias="MAX_RECURSION_LIMIT", default=10, ge=4)


settings = Settings()
