from app.core.config import settings
from app.infra.database import connect

BUYER = settings.buyer


def get_order(order_id):
    with connect() as db:
        return db.execute(
            "SELECT * FROM orders WHERE id=%s AND buyer=%s", (order_id, BUYER)
        ).fetchone()


def list_orders():
    with connect() as db:
        return db.execute(
            "SELECT * FROM orders WHERE buyer=%s ORDER BY id", (BUYER,)
        ).fetchall()
