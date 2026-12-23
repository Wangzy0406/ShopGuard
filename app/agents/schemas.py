from typing import Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

Intent = Literal[
    "after_sales",
    "order",
    "ticket",
    "chitchat",
    "human_handoff",
    "cancel",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结构化输出模型。"""

    intent: Intent = Field(description="本轮用户消息应该路由到的工作流节点")
    reason: str = Field(description="判断该意图的简短理由")
    order_id: str | None = Field(
        default=None,
        description="如果用户提到了订单号（如 SG1001），提取出来；否则为 null",
    )


class ShopGuardState(MessagesState):
    """ShopGuard 多智能体主图共享状态。"""

    previous_workflow: str
    active_workflow: str
    # 记录最近一次有效业务工作流（after_sales / order / ticket），闲聊或寒暄时不覆盖
    last_business_workflow: str
    # 连续闲聊轮次计数器，超过阈值自动熔断引导回售后业务
    chitchat_count: int
    order: str
    topic: str
    pending: str
    sources: list[dict]
