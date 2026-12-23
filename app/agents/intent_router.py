"""ShopGuard 意图路由模块（P0 精修版）：
1. 规则优先级严格分层：
   - 最高优先级：高危安全/监管投诉（起火/冒烟/受伤/12315/起诉），不可被“不要提交工单”等否定词截胡；
   - 寒暄直返（greeting / thanks / goodbye），命中直接 Command(goto=END)；
   - 取消工单/否定表达（如“我不想提交工单 SG1002”“不要提交了”），绝不误进建单；
   - 明确建工单（排除“可以提交工单吗/怎么提交”等政策疑问句）与补充待建工单订单号（排除切换去查物流）；
2. 大模型 Pydantic 结构化意图识别：
   - 修正上一轮工作流取值（读取刚刚结束的 active_workflow 而非上上轮的 previous_workflow）；
   - 结合 last_business_workflow、当前订单号、最近 6 条有效历史恢复多轮业务上下文。
"""

import logging
import re
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agents.schemas import RouteResult, ShopGuardState
from app.core.config import settings
from app.core.llm import create_chat_model

logger = logging.getLogger("uvicorn.error")

ORDER_PATTERN = re.compile(r"\bSG\d{4}\b|SG\d{4}(?!\d)", re.IGNORECASE)

SocialIntent = Literal["greeting", "thanks", "goodbye"]

SOCIAL_PATTERNS: dict[SocialIntent, tuple[str, ...]] = {
    "greeting": (
        r"(你|您)?好(呀|啊|哦|嘛)?",
        r"嗨+",
        r"哈喽",
        r"hello",
        r"hi",
        r"在吗",
        r"在不在",
        r"早上好",
        r"下午好",
        r"晚上好",
        r"你是谁",
    ),
    "thanks": (
        r"谢谢(你|您)?(啦|呀|哦)?",
        r"多谢(你|您)?",
        r"感谢(你|您)?",
        r"辛苦了",
        r"太感谢了",
    ),
    "goodbye": (
        r"再见",
        r"拜拜",
        r"先这样(吧)?",
        r"没事了",
        r"不用了谢谢",
        r"bye",
    ),
}

SOCIAL_RESPONSES: dict[SocialIntent, str] = {
    "greeting": "你好，我是 ShopGuard 智能售后助手，可以帮你查询订单物流、解答退换货与保修政策，或协助提交售后工单。",
    "thanks": "不客气！如果后续还有订单、退换货或售后法规问题，随时告诉我。",
    "goodbye": "好的，祝您生活愉快！后续有需要随时再来联系我。",
}

# 高危安全与监管升级关键词（最高优先级，不能被取消工单等词覆盖）
HIGH_RISK_SAFETY_RE = re.compile(
    r"12315|市场监管|消协|媒体曝光|起诉|法院|起火|冒烟|爆炸|触电|过敏|烫伤|人身伤害|严重安全|投诉你们"
)
HUMAN_REQUEST_RE = re.compile(r"转人工|找人工|联系人工|人工客服")
NEGATED_HUMAN_RE = re.compile(r"(不|别|不用|不要|不想|无需|取消).{0,3}(转人工|找人工|联系人工|人工客服)")

# 取消/拒绝建工单表达
CANCEL_TICKET_RE = re.compile(
    r"(不想|不要|不用|别|无需|取消|放弃|暂不|不打算).{0,4}(提交|创建|新建|发起|建)?(工单|人工)"
    r"|^(不用了|算了|取消工单|不提交了|不要提交)[！!。 ]*$"
)

# 明确发起建工单命令（必须同时排除否定词和疑问咨询词）
TICKET_CMD_RE = re.compile(r"提交工单|创建工单|新建工单|建工单|发起工单")
TICKET_QUESTION_RE = re.compile(
    r"如何|怎么|怎样|能否|能不能|可以.{0,8}(吗|么|\?|？)|是否可以|要不要|流程|规则|条件|需要什么"
)
# 当 pending 存在但用户明显切去了别的话题时，不要强行归为补充工单订单号
TOPIC_SWITCH_RE = re.compile(
    r"查询|查一下|查单|物流|到哪|多少钱|发货|快递|退货|退款|运费|保修|换货|发票|法规|条例|政策"
)


def normalize_message(message: str) -> str:
    return re.sub(r"[\s，。！？、,.!?~～]", "", message).lower()


def match_social_intent(message: str) -> SocialIntent | None:
    normalized = normalize_message(message)
    for intent, patterns in SOCIAL_PATTERNS.items():
        if any(re.fullmatch(p, normalized) for p in patterns):
            return intent
    return None


def extract_order_id(text: str) -> str | None:
    m = ORDER_PATTERN.search(text.upper())
    return m.group() if m else None


def build_recent_history(messages: list[BaseMessage], limit: int = 6) -> str:
    valid: list[str] = []
    for msg in messages[:-1]:
        if isinstance(msg, HumanMessage):
            txt = msg.text.strip()
            if txt:
                valid.append(f"用户: {txt[:180]}")
        elif isinstance(msg, AIMessage):
            if getattr(msg, "tool_calls", None):
                continue
            txt = msg.text.strip()
            if txt:
                valid.append(f"助手: {txt[:180]}")
    return "\n".join(valid[-limit:]) if valid else "（无历史对话）"


ROUTER_SYSTEM_PROMPT = """
你是 ShopGuard 电商售后平台的意图路由专家。请结合用户的当前消息、最近多轮对话历史以及业务状态（刚刚结束的上一轮工作流、最近有效业务工作流、当前订单号），准确判断本轮应交由哪个工作流处理。

intent 只能从以下选项中选择：
- after_sales：咨询退换货规则、七日无理由、商品完好标准、运费承担、退款到账时效、15天换货、保修维修免责、物流48小时异常/快递柜法规、破损少件、电子发票、取消订单或改地址规则、工单提交条件/流程咨询（如“SG1002 可以提交工单吗？”），或结合订单状态的综合售后咨询。
- order：单纯查询订单信息、商品、金额、发货或物流进度（包括上下文追问，如“它现在到哪了”“先帮我查询 SG1002 的物流”）。
- ticket：用户**明确且肯定地要求立即提交/创建工单**（例如“提交工单 SG1001 耳机破损”）。若用户是在**询问能否/如何提交工单**，应选 after_sales；若用户表达**不想/不要提交工单**，应选 cancel。
- human_handoff：涉及人身安全/起火冒烟/过敏、威胁投诉12315或媒体曝光/起诉、大额纠纷、情绪激烈投诉或明确要求人工客服介入。安全风险优先于取消工单。
- chitchat：与电商订单、售后、物流、消费维权完全无关的日常闲聊（如聊天气、讲笑话、问心情）。
- cancel：用户明确取消刚才准备提交的工单或拒绝建工单/转人工。
- fallback：乱码或完全无法判断意图的输入。

重要规则：
1. 若用户中间穿插了寒暄或闲聊，本轮又提出指代性追问（如“那它到哪了”“那运费谁出”），请优先参考【最近有效业务工作流】、【当前订单号】和【最近对话历史】恢复业务意图。
2. 切勿把疑问句（“可以提交工单吗？”）或否定句（“我不想提交工单”）误判为 ticket！
""".strip()


class IntentRouter:
    """混合意图路由器：安全护栏 > 寒暄直返 > 取消/明确建单护栏 > 大模型 Pydantic 结构化分类。"""

    def __init__(self) -> None:
        self._route_model = None

    def _get_route_model(self):
        if self._route_model is None:
            base = create_chat_model(
                settings.intent_model,
                temperature=0.0,
                streaming=False,
                timeout=45.0,
            )
            try:
                self._route_model = base.with_structured_output(
                    RouteResult, method="function_calling"
                )
            except Exception:
                self._route_model = base.with_structured_output(RouteResult)
        return self._route_model

    async def aroute(self, state: ShopGuardState) -> str | RouteResult:
        messages = state["messages"]
        query = messages[-1].text.strip()
        mentioned_order = extract_order_id(query)
        pending = state.get("pending", "")

        # 1. 最高优先级安全护栏：起火/冒烟/受伤/12315/起诉等高危场景，绝不被取消工单截胡
        if HIGH_RISK_SAFETY_RE.search(query):
            return RouteResult(
                intent="human_handoff",
                reason="命中高危安全或监管客诉规则（最高优先级）",
                order_id=mentioned_order,
            )

        if HUMAN_REQUEST_RE.search(query) and not NEGATED_HUMAN_RE.search(query):
            return RouteResult(
                intent="human_handoff",
                reason="用户明确要求转接人工客服",
                order_id=mentioned_order,
            )

        # 2. 寒暄快速拦截（0 模型调用）
        social = match_social_intent(query)
        if social:
            logger.info("命中寒暄规则 [%s]，直接返回固定回复", social)
            return SOCIAL_RESPONSES[social]

        # 3. 否定/取消建工单拦截（必须在明确建工单之前，拦截“我不想提交工单 SG1002”）
        if CANCEL_TICKET_RE.search(query) or NEGATED_HUMAN_RE.search(query):
            return RouteResult(
                intent="cancel",
                reason="命中取消或拒绝提交工单规则",
                order_id=mentioned_order,
            )

        # 4. 明确且肯定地要求提交工单（排除“可以提交工单吗？”等咨询类疑问句）
        if TICKET_CMD_RE.search(query) and not TICKET_QUESTION_RE.search(query):
            return RouteResult(
                intent="ticket",
                reason="用户明确要求创建售后工单",
                order_id=mentioned_order,
            )

        # 5. 等待补充订单号时，仅当用户确实是在补充单号且没有切换到查单/政策咨询时，才继续建单
        if mentioned_order and pending and not TOPIC_SWITCH_RE.search(query):
            return RouteResult(
                intent="ticket",
                reason="用户补充了待建工单所需订单号",
                order_id=mentioned_order,
            )

        # 6. 大模型 Pydantic 结构化意图识别
        # 修复 off-by-one：aroute 执行时，state["active_workflow"] 才是刚刚结束的上一轮工作流
        just_finished_workflow = state.get("active_workflow") or "无"
        recent_history = build_recent_history(messages, limit=6)
        user_prompt = (
            f"【刚刚结束的上一轮工作流】：{just_finished_workflow}\n"
            f"【最近有效业务工作流】：{state.get('last_business_workflow') or '无'}\n"
            f"【当前关联订单号】：{mentioned_order or state.get('order') or '无'}\n"
            f"【近期售后话题】：{state.get('topic') or '无'}\n"
            f"【最近对话历史】：\n{recent_history}\n\n"
            f"【当前用户消息】：{query}"
        )

        try:
            result: RouteResult = await self._get_route_model().ainvoke(
                [
                    SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            if mentioned_order and not result.order_id:
                result.order_id = mentioned_order
            # 二次防线：若 LLM 误把否定/疑问句判为 ticket，强制纠正
            if result.intent == "ticket":
                if CANCEL_TICKET_RE.search(query):
                    result = RouteResult(intent="cancel", reason="否定句防线纠正为 cancel", order_id=mentioned_order)
                elif TICKET_QUESTION_RE.search(query):
                    result = RouteResult(intent="after_sales", reason="疑问咨询防线纠正为 after_sales", order_id=mentioned_order)
            logger.info(
                "LLM 意图识别完成: intent=%s, order=%s, reason=%s",
                result.intent,
                result.order_id,
                result.reason,
            )
            return result
        except Exception:
            logger.exception("LLM 意图识别异常，启用规则降级")
            return self._fallback_rule(query, state, mentioned_order)

    def _fallback_rule(
        self, query: str, state: ShopGuardState, mentioned_order: str | None
    ) -> RouteResult:
        if re.search(
            r"退货|退款|运费|邮费|换货|维修|保修|发票|地址|取消订单|少件|破损|物流异常|快递柜|驿站|假一赔三|消保|法规|售后|质量|工单",
            query,
        ):
            return RouteResult(
                intent="after_sales", reason="规则降级: 命中售后政策词", order_id=mentioned_order
            )
        if mentioned_order or re.search(r"订单|物流|到哪|多少钱|发货|快递|签收", query):
            return RouteResult(
                intent="order", reason="规则降级: 命中查单词", order_id=mentioned_order
            )
        if re.search(r"那它|那个|这个|多少钱|多久|几天|到哪", query) and state.get(
            "last_business_workflow"
        ):
            return RouteResult(
                intent=state["last_business_workflow"],
                reason="规则降级: 依据最近有效业务工作流恢复上下文",
                order_id=mentioned_order,
            )
        return RouteResult(intent="chitchat", reason="规则降级: 默认归入闲聊")


intent_router = IntentRouter()
