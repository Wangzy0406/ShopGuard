"""由 FastAPI 随应用启动的本地 MCP 服务。"""

from mcp.server.mcpserver import MCPServer

from app.modules.order.service import describe_order
from app.modules.ticket.service import submit_ticket

server = MCPServer("ShopGuard")


@server.tool()
def lookup_order(order_id: str) -> str:
    """查询当前买家的订单、金额和物流。"""
    return describe_order(order_id)


@server.tool()
def create_ticket(order_id: str, reason: str) -> str:
    """仅在用户明确要求时提交模拟工单，同一订单只保留一份待处理工单。"""
    return submit_ticket(order_id, reason)


if __name__ == "__main__":
    server.run(transport="stdio")
