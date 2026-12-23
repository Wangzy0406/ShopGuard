from app.modules.ticket.repository import create_pending


def submit_ticket(order_id: str, reason: str) -> str:
    ticket_id, created = create_pending(order_id, reason)
    if created:
        return f"已为 {order_id} 创建本地工单 #{ticket_id}，等待处理。尚未执行退款。"
    if ticket_id:
        return f"已有待处理工单 #{ticket_id}，无需重复提交。"
    return "未找到该订单，未创建工单。"
