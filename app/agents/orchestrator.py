"""ShopGuard 多智能体主图编排（P0 精修版）：
- route_node 使用 LangGraph Command 动态路由，并在进入业务分支时显式清零 chitchat_count；
- 写入类高危操作 support_agent 接入 LangGraph Human-in-the-loop (interrupt + Command(resume=...)) 二次确认：
  先生成工单草稿并暂停图执行，待用户明确确认后再调 MCP 写入数据库，彻底杜绝误建工单；
- 只读查询走 ReAct Tool-Calling 子图与确定性 MCP 查单；
- 高危安全与监管投诉走 human_handoff 节点。
"""

import re
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agents.after_sales_advisor import init_after_sales_advisor
from app.agents.chitchat import init_chitchat_agent
from app.agents.intent_router import extract_order_id, intent_router
from app.agents.schemas import Intent, ShopGuardState
from app.core.llm import answer

BUSINESS_WORKFLOWS = ("after_sales", "order", "ticket")


def _clean_ticket_reason(raw: str, order_id: str) -> str:
    """清理工单描述前缀，保留核心问题描述。"""
    cleaned = re.sub(
        r"^(请|帮我|麻烦|我要|我想|立即)?(提交|创建|新建|发起|建)工单[:：\s]*",
        "",
        raw.strip(),
    )
    if order_id:
        cleaned = re.sub(rf"\b{re.escape(order_id)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" ，,。:：-")
    return cleaned or raw.strip()


def create_graph(saver, tools):
    async def route_node(
        state: ShopGuardState,
    ) -> Command[
        Literal[
            "after_sales",
            "order",
            "ticket",
            "chitchat",
            "human_handoff",
            "cancel",
            "fallback",
            "__end__",
        ]
    ]:
        previous_workflow = state.get("active_workflow", "")
        last_business_workflow = state.get("last_business_workflow", "")
        current_order = state.get("order", "")
        pending = state.get("pending", "")

        result = await intent_router.aroute(state)

        # 1. 命中规则寒暄：直接 Command(goto=END)，不覆盖 last_business_workflow
        if isinstance(result, str):
            get_stream_writer()({"stage": "greeting"})
            get_stream_writer()({"text": result})
            return Command(
                update={
                    "previous_workflow": previous_workflow,
                    "active_workflow": "greeting",
                    "last_business_workflow": last_business_workflow,
                    "messages": [AIMessage(content=result)],
                },
                goto=END,
            )

        intent: Intent = result.intent
        query_order = result.order_id or extract_order_id(state["messages"][-1].text)
        new_order = query_order.upper() if query_order else current_order
        is_business = intent in BUSINESS_WORKFLOWS
        new_last_business = intent if is_business else last_business_workflow

        update: dict = {
            "previous_workflow": previous_workflow,
            "active_workflow": intent,
            "last_business_workflow": new_last_business,
            "order": new_order,
            "pending": pending if intent == "ticket" else "",
        }
        # 进入有效业务流时显式清零闲聊计数，保证持久化状态干净清晰
        if is_business:
            update["chitchat_count"] = 0

        get_stream_writer()({"stage": intent})
        return Command(update=update, goto=intent)

    async def order_agent(state: ShopGuardState) -> dict:
        order_id = state.get("order", "")
        if not order_id:
            return answer("请提供需要查询的订单号（例如 SG1001、SG1002 或 SG1003）。")
        get_stream_writer()({"progress": f"正在通过 MCP 查询订单 {order_id}…"})
        result = await tools.call_tool("lookup_order", {"order_id": order_id})
        return answer(
            result.content[0].text if not result.is_error else "查单失败，请核对订单号后重试。"
        )

    async def support_agent(state: ShopGuardState) -> dict:
        raw_reason = state.get("pending") or state["messages"][-1].text
        order_id = state.get("order", "")
        if not order_id:
            return {
                **answer("请补充订单号（如 SG1001），我将为您生成售后工单草稿供确认。"),
                "pending": raw_reason,
            }

        reason = _clean_ticket_reason(raw_reason, order_id)
        draft = {
            "type": "ticket_confirm",
            "order_id": order_id,
            "reason": reason,
            "message": (
                "已为您生成售后工单草稿，请确认是否提交（未确认前不会写入数据库）：\n"
                f"- 订单编号：{order_id}\n"
                f"- 问题描述：{reason}\n\n"
                "请点击下方「确认提交」或回复“确认”；如需取消请点击「取消」或回复“取消”。"
            ),
        }

        # Human-in-the-loop：写入数据库前暂停图执行，等待用户通过 Command(resume=...) 确认
        decision = interrupt(draft)

        if not isinstance(decision, dict) or not decision.get("approved"):
            if isinstance(decision, dict) and decision.get("silent"):
                return {"pending": ""}
            get_stream_writer()({"stage": "cancel"})
            return {
                **answer("已取消创建工单，未执行任何写入操作。如需其他帮助请随时告诉我。"),
                "pending": "",
            }

        get_stream_writer()({"stage": "ticket"})
        get_stream_writer()({"progress": f"已确认，正在通过 MCP 为 {order_id} 创建工单…"})
        result = await tools.call_tool(
            "create_ticket", {"order_id": order_id, "reason": reason}
        )
        return {
            **answer(
                result.content[0].text if not result.is_error else "工单提交失败，请重试。"
            ),
            "pending": "",
        }

    def human_handoff_node(state: ShopGuardState) -> dict:
        order_id = state.get("order") or "未提供"
        query = state["messages"][-1].text.strip()
        summary = (
            "您的反馈已标记为优先人工处理，正在为您转接人工售后专席，请耐心等待。\n\n"
            f"【交接摘要】\n"
            f"- 关联订单：{order_id}\n"
            f"- 诉求概要：{query[:120]}\n"
            f"- 处理提醒：高风险/客诉场景由人工专席核实处理，AI 不擅自承诺赔付或退款。"
        )
        return answer(summary)

    def cancel_node(state: ShopGuardState) -> dict:
        return {
            **answer("好的，本轮未提交任何工单。如需查询订单或咨询售后政策，随时告诉我。"),
            "pending": "",
        }

    def fallback_node(state: ShopGuardState) -> dict:
        return answer(
            "抱歉，暂时没有理解您的问题。您可以尝试发送“查询 SG1002 物流”、“退货运费谁承担？”或“提交工单 SG1001 耳机破损”。"
        )

    graph = StateGraph(ShopGuardState)
    graph.add_node("route", route_node)
    graph.add_node("after_sales", init_after_sales_advisor(tools))
    graph.add_node("order", order_agent)
    graph.add_node("ticket", support_agent)
    graph.add_node("chitchat", init_chitchat_agent())
    graph.add_node("human_handoff", human_handoff_node)
    graph.add_node("cancel", cancel_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "route")
    for terminal in (
        "after_sales",
        "order",
        "ticket",
        "chitchat",
        "human_handoff",
        "cancel",
        "fallback",
    ):
        graph.add_edge(terminal, END)

    return graph.compile(checkpointer=saver)
