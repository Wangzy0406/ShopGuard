from app.core.config import settings
from app.infra.database import connect

BUYER = settings.buyer


def create_pending(order_id, reason):
    with connect() as db:
        row = db.execute(
            """INSERT INTO tickets(order_id,reason)
            SELECT id,%s FROM orders WHERE id=%s AND buyer=%s
            ON CONFLICT (order_id) WHERE status='待处理' DO NOTHING RETURNING id""",
            (reason, order_id, BUYER),
        ).fetchone()
        if row:
            return row["id"], True
        old = db.execute(
            """SELECT t.id FROM tickets t JOIN orders o ON t.order_id=o.id
            WHERE o.buyer=%s AND o.id=%s AND t.status='待处理'""",
            (BUYER, order_id),
        ).fetchone()
        return (old["id"] if old else None), False


def list_tickets():
    with connect() as db:
        return db.execute(
            """SELECT t.id,t.order_id,t.reason,t.status,i.ticket_id IS NOT NULL AS received
            FROM tickets t JOIN orders o ON t.order_id=o.id LEFT JOIN inbox i ON i.ticket_id=t.id
            WHERE o.buyer=%s ORDER BY t.id DESC LIMIT 20""",
            (BUYER,),
        ).fetchall()
