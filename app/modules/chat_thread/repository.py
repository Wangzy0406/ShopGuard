import re

from app.core.config import settings
from app.infra.database import connect

BUYER = settings.buyer


def _make_title(text: str, max_len: int = 24) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return "新对话"
    return clean[:max_len] + "…" if len(clean) > max_len else clean


def upsert_thread(thread_id: str, first_query: str) -> None:
    title = _make_title(first_query)
    with connect() as db:
        db.execute(
            """
            INSERT INTO chat_threads(id, buyer, title)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE
                SET updated_at = now()
            WHERE chat_threads.buyer = EXCLUDED.buyer
            """,
            (thread_id, BUYER, title),
        )


def insert_legacy_thread(thread_id: str, title: str, ts: str | None = None) -> None:
    clean_title = _make_title(title)
    with connect() as db:
        db.execute(
            """
            INSERT INTO chat_threads(id, buyer, title, created_at, updated_at)
            VALUES (%s, %s, %s, COALESCE(%s::timestamptz, now()), COALESCE(%s::timestamptz, now()))
            ON CONFLICT (id) DO NOTHING
            """,
            (thread_id, BUYER, clean_title, ts, ts),
        )


def list_threads(limit: int = 30) -> list[dict]:
    with connect() as db:
        rows = db.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM chat_threads
            WHERE buyer=%s
            ORDER BY updated_at DESC
            LIMIT %s
            """,
            (BUYER, limit),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "created_at": r["created_at"].isoformat() if r.get("created_at") else "",
            "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else "",
        }
        for r in rows
    ]


def list_checkpoint_threads(limit: int = 30) -> list[dict]:
    with connect() as db:
        return db.execute(
            """
            SELECT thread_id, MAX(checkpoint->>'ts') AS last_ts
            FROM checkpoints
            WHERE thread_id LIKE %s AND checkpoint_ns = ''
            GROUP BY thread_id
            ORDER BY last_ts DESC NULLS LAST
            LIMIT %s
            """,
            (f"buyer-{BUYER}:%", limit),
        ).fetchall()


def delete_thread(thread_id: str) -> bool:
    scoped_id = f"buyer-{BUYER}:{thread_id}"
    with connect() as db:
        row = db.execute(
            "DELETE FROM chat_threads WHERE id=%s AND buyer=%s RETURNING id",
            (thread_id, BUYER),
        ).fetchone()
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            db.execute(f"DELETE FROM {table} WHERE thread_id=%s", (scoped_id,))
    return bool(row)
