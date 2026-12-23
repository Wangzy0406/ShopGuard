"""ShopGuard 售后顾问子图（P2：真正的 ReAct Tool-Calling 子 Agent）：
- 绑定两个只读工具：
  1. lookup_order：通过 stdio MCP 客户端查询当前买家订单与物流；
  2. retrieve_after_sales_policy：通过 Milvus 混合检索 + Cross-Encoder 重排 + PostgreSQL 父块回查获取政策法规依据。
- 写入类高危工具（创建工单）不暴露给自由 ReAct 循环，由主图确定性 support_agent 节点把关（读写分离安全架构）。
"""

import asyncio
import json
import logging

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.agents.schemas import ShopGuardState
from app.core.config import settings
from app.core.llm import answer, create_chat_model
from app.rag.retriever import retriever

logger = logging.getLogger("uvicorn.error")

MAX_TOOL_ROUNDS = 3

ADVISOR_SYSTEM_PROMPT = """
你是 ShopGuard 智能电商售后顾问，负责准确解答用户的退换货、运费、退款时效、保修维修、物流异常、发票、消费者权益法规以及结合订单状态的综合售后问题。

你拥有两个只读工具：
1. `retrieve_after_sales_policy`：检索 ShopGuard 平台售后规范及国家电商/消保/快递法规 PDF 知识库。
2. `lookup_order`：通过 MCP 查询指定订单编号（如 SG1001）的商品、实付金额、订单状态与物流轨迹。

行为规范：
- 凡涉及退换货规则、运费承担、保修期限、免责条件、发票、快递投递法规或消保条例的问题，**必须先调用 `retrieve_after_sales_policy` 检索真实条款**，严禁凭空编造规则！
- 如果用户的问题涉及具体订单（例如“SG1001 耳机坏了能保修吗？”或当前会话已有订单号且用户追问该订单售后），先调用 `lookup_order` 核实商品和签收状态，再结合条款回答。
- 回答要准确、条理清晰、尽量引用条款名称和关键条件（如天数、免责情形、适用前提）。
- 如果知识库未覆盖或属于知识库外的问题，必须如实说明“当前知识库暂无相关依据”，建议用户转接人工客服核实，切勿杜撰。
- 你没有直接办理退款或建工单的权限；如用户需要提工单，请告知其发送“提交工单 + 订单号 + 问题描述”。
""".strip()


def _select_advisor_messages(messages: list[BaseMessage], current_order: str) -> list[BaseMessage]:
    """保留最近多轮有效上下文 + 当前轮次的完整工具调用链路。"""
    # 找到最后一条 HumanMessage 的位置，保证本轮的 AIMessage(tool_calls) 与 ToolMessage 全部保留
    last_human_idx = 0
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            last_human_idx = idx
            break

    history: list[BaseMessage] = []
    for m in messages[:last_human_idx]:
        if isinstance(m, HumanMessage) and m.text.strip():
            history.append(m)
        elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", None) and m.text.strip():
            history.append(m)
    # 最多带最近 6 条历史对话 + 当前轮全部消息
    selected = history[-6:] + list(messages[last_human_idx:])

    sys_content = ADVISOR_SYSTEM_PROMPT
    if current_order:
        sys_content += f"\n\n【当前会话已关联订单号】：{current_order}（若用户使用“它/这个订单/买的耳机”等指代，可直接使用该订单号调用 lookup_order）"
    return [SystemMessage(content=sys_content)] + selected


def init_after_sales_advisor(mcp_tools):
    """构建带 MCP 查单与 RAG 检索工具的 ReAct 售后顾问子图。"""

    @tool("lookup_order")
    async def lookup_order_tool(order_id: str) -> str:
        """通过 MCP 服务查询当前买家的订单商品、金额、发货状态与物流进度。参数 order_id 如 SG1001。"""
        oid = order_id.strip().upper()
        get_stream_writer()({"progress": f"正在通过 MCP 查询订单 {oid}…"})
        result = await mcp_tools.call_tool("lookup_order", {"order_id": oid})
        if result.is_error:
            return "查询订单失败，请提示用户核对订单号后重试。"
        return result.content[0].text

    @tool("retrieve_after_sales_policy")
    async def retrieve_after_sales_policy_tool(query: str, category: str = "") -> str:
        """检索 ShopGuard 售后规范手册及国家网购七日无理由退货、消保法实施条例、快递市场管理办法等 PDF 条款。
        可选 category 过滤：platform_policy（平台售后规范）、return_regulation（七日无理由退货办法）、
        consumer_law（消保法实施条例）、logistics_regulation（快递市场管理办法）；不确定时留空以跨文档检索。
        """
        get_stream_writer()({"progress": "正在检索售后政策与法规知识库…"})
        valid_cat = (
            category
            if category
            in ("platform_policy", "return_regulation", "consumer_law", "logistics_regulation")
            else None
        )
        docs = await asyncio.to_thread(
            retriever.retrieve, query, k=3, category=valid_cat
        )
        # 如果按类目过滤无结果，自动放宽为全库检索
        if not docs and valid_cat:
            docs = await asyncio.to_thread(retriever.retrieve, query, k=3, category=None)
        if not docs:
            return "未检索到相关条款依据。"

        get_stream_writer()({"sources": docs})
        blocks = []
        for idx, d in enumerate(docs, start=1):
            blocks.append(
                f"[条款{idx}] 来源：{d['doc_name']}（第{d['page_start']}页）\n"
                f"章节：{' / '.join(d.get('section_path', []))}\n"
                f"内容：{d['content']}"
            )
        return "\n\n".join(blocks)

    tool_list = [retrieve_after_sales_policy_tool, lookup_order_tool]
    tool_map = {t.name: t for t in tool_list}

    llm_with_tools = None

    def get_bound_llm():
        nonlocal llm_with_tools
        if llm_with_tools is None:
            base = create_chat_model(
                settings.chat_model,
                temperature=0.2,
                streaming=True,
                timeout=90.0,
            )
            llm_with_tools = base.bind_tools(tool_list)
        return llm_with_tools

    async def agent_node(state: ShopGuardState) -> dict:
        prompt_msgs = _select_advisor_messages(
            state["messages"], state.get("order", "")
        )
        # 统计本轮已经执行过的工具轮次，防止死循环
        last_human_idx = 0
        for idx in range(len(state["messages"]) - 1, -1, -1):
            if isinstance(state["messages"][idx], HumanMessage):
                last_human_idx = idx
                break
        tool_rounds = sum(
            1
            for m in state["messages"][last_human_idx:]
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
        )

        # 若已达到工具调用上限，改用不绑工具的纯文本模型做最终汇总
        model = (
            create_chat_model(settings.chat_model, temperature=0.2, streaming=True)
            if tool_rounds >= MAX_TOOL_ROUNDS
            else get_bound_llm()
        )

        merged: AIMessageChunk | None = None
        streamed_any = False
        try:
            async for chunk in model.astream(prompt_msgs):
                merged = chunk if merged is None else merged + chunk
                part = chunk.content if isinstance(chunk.content, str) else ""
                # 仅在没有工具调用块时流式输出给前端
                if part and not getattr(chunk, "tool_call_chunks", None):
                    streamed_any = True
                    get_stream_writer()({"text": part})
        except Exception:
            logger.exception("售后顾问模型调用异常")
            return answer("抱歉，当前售后顾问模型服务暂时不可用，请稍后重试或转人工处理。")

        if merged is None:
            return answer("暂时无法生成回答，请稍后再试。")

        final_msg = AIMessage(
            content=merged.content or "",
            tool_calls=list(merged.tool_calls) if merged.tool_calls else [],
        )

        # 兜底：若模型最终无工具调用也无流式文本，补发完整内容
        if not final_msg.tool_calls and not streamed_any:
            fallback_text = (
                final_msg.text.strip()
                or "当前知识库暂无相关依据，建议您补充具体信息或联系人工客服核实。"
            )
            get_stream_writer()({"text": fallback_text})
            final_msg = AIMessage(content=fallback_text)

        return {"messages": [final_msg]}

    async def tool_node(state: ShopGuardState) -> dict:
        last_ai = state["messages"][-1]
        tool_messages: list[ToolMessage] = []
        latest_sources = state.get("sources", [])
        latest_order = state.get("order", "")
        latest_topic = state.get("topic", "")

        for tc in getattr(last_ai, "tool_calls", []) or []:
            name = tc["name"]
            args = tc.get("args", {})
            call_id = tc.get("id", name)
            fn = tool_map.get(name)
            if not fn:
                tool_messages.append(
                    ToolMessage(content=f"未知工具: {name}", tool_call_id=call_id)
                )
                continue
            try:
                if name == "lookup_order" and args.get("order_id"):
                    latest_order = str(args["order_id"]).strip().upper()
                if name == "retrieve_after_sales_policy" and args.get("query"):
                    latest_topic = str(args["query"])[:80]
                    # 同步捕获最新召回文档写入 state.sources
                    valid_cat = (
                        args.get("category")
                        if args.get("category")
                        in (
                            "platform_policy",
                            "return_regulation",
                            "consumer_law",
                            "logistics_regulation",
                        )
                        else None
                    )
                    get_stream_writer()({"progress": "正在检索售后政策与法规知识库…"})
                    docs = await asyncio.to_thread(
                        retriever.retrieve, args["query"], k=3, category=valid_cat
                    )
                    if not docs and valid_cat:
                        docs = await asyncio.to_thread(
                            retriever.retrieve, args["query"], k=3, category=None
                        )
                    if docs:
                        latest_sources = docs
                        get_stream_writer()({"sources": docs})
                        output = "\n\n".join(
                            f"[条款{i}] 来源：{d['doc_name']}（第{d['page_start']}页）\n"
                            f"章节：{' / '.join(d.get('section_path', []))}\n"
                            f"内容：{d['content']}"
                            for i, d in enumerate(docs, start=1)
                        )
                    else:
                        output = "未检索到相关条款依据。"
                else:
                    output = await fn.ainvoke(args)
                    if not isinstance(output, str):
                        output = json.dumps(output, ensure_ascii=False)
            except Exception as exc:
                logger.exception("执行工具 %s 失败", name)
                output = f"工具执行失败: {exc}"

            tool_messages.append(ToolMessage(content=output, tool_call_id=call_id))

        return {
            "messages": tool_messages,
            "sources": latest_sources,
            "order": latest_order,
            "topic": latest_topic,
        }

    def should_continue(state: ShopGuardState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(ShopGuardState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile()
