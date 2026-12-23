"""ShopGuard 闲聊子图：
- 通过 chitchat_count 统计连续闲聊次数；
- 上一轮不是闲聊时自动清零；
- 连续闲聊达到上限（默认 2 次）时直接熔断，不调用大模型，返回固定业务引导语并结束。
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph

from app.agents.schemas import ShopGuardState
from app.core.config import settings
from app.core.llm import answer, create_chat_model, stream_model_reply

logger = logging.getLogger("uvicorn.error")

CHITCHAT_SYSTEM_PROMPT = """
你是 ShopGuard 电商售后平台的智能客服，负责处理与售后业务无关的普通闲聊。

要求：
1. 回复友好、自然，简明扼要，最多两句话。
2. 不假装有个人经历、情感或实时联网能力（不要编造实时天气或新闻）。
3. 严禁编造或描述任何订单状态，不可承诺退款或代办业务。
4. 每次回复末尾自然引导用户回到订单查询、退换货政策咨询或售后工单服务。
""".strip()

LIMIT_REPLY = (
    "我主要负责协助处理 ShopGuard 的订单物流查询、退换货与保修政策咨询以及售后工单服务，"
    "请直接告诉我您需要查询的订单号或售后问题吧。"
)


class ChitChatWorkflow:
    def __init__(self) -> None:
        self._model = None

    def _get_model(self):
        if self._model is None:
            self._model = create_chat_model(
                settings.chitchat_model,
                temperature=0.6,
                streaming=True,
                timeout=60.0,
            )
        return self._model

    async def chitchat_node(self, state: ShopGuardState) -> dict:
        max_count = settings.max_chitchat_count
        count = state.get("chitchat_count", 0)

        # 上一轮不是闲聊，重置连续闲聊计数
        if state.get("previous_workflow") != "chitchat":
            count = 0

        # 连续闲聊次数达到上限：直接熔断返回固定引导，不消耗大模型 Token
        if count >= max_count:
            logger.info("连续闲聊次数 (%d) 达到上限 (%d)，触发熔断并引导回业务", count, max_count)
            return {
                **answer(LIMIT_REPLY),
                "chitchat_count": count + 1,
            }

        logger.info("进入闲聊子图，当前连续闲聊次数: %d/%d", count + 1, max_count)
        # 仅携带最近几条纯文本对话，避免把冗长工具结果带进闲聊
        recent = [
            m
            for m in state["messages"][-6:]
            if isinstance(m, (HumanMessage, AIMessage))
            and not getattr(m, "tool_calls", None)
            and m.text
        ]
        result = await stream_model_reply(
            self._get_model(),
            [SystemMessage(content=CHITCHAT_SYSTEM_PROMPT)] + recent,
            fallback=LIMIT_REPLY,
        )
        return {
            **result,
            "chitchat_count": count + 1,
        }

    def build(self):
        builder = StateGraph(ShopGuardState)
        builder.add_node("chitchat", self.chitchat_node)
        builder.set_entry_point("chitchat")
        builder.set_finish_point("chitchat")
        return builder.compile()


def init_chitchat_agent():
    return ChitChatWorkflow().build()
