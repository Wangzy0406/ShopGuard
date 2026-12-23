from app.modules.order.repository import get_order, list_orders
from app.modules.ticket.repository import list_tickets


def overview():
    return dict(orders=list_orders(), tickets=list_tickets())


def describe_order(order_id: str) -> str:
    row = get_order(order_id)
    if not row:
        return "未找到该订单，请核对订单号。"
    return f"{order_id} · {row['product']}，实付 ¥{row['amount']}。{row['status']}，{row['logistics']}。"
