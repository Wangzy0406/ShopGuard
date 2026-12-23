from app.infra.database import connect
from app.rag.models import ParentChunk


class ParentChunkRepository:
    """PostgreSQL 父知识块仓储，负责父块入库与按检索相关性顺序回查。"""

    def replace_all(self, chunks: list[ParentChunk]) -> None:
        with connect() as db:
            db.execute("TRUNCATE TABLE parent_chunks")
            for c in chunks:
                db.execute(
                    """
                    INSERT INTO parent_chunks
                        (id, doc_name, category, title, section_path, page_start, content)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        c.id,
                        c.doc_name,
                        c.category,
                        c.title,
                        c.section_path,
                        c.page_start,
                        c.content,
                    ),
                )

    def count(self) -> int:
        with connect() as db:
            row = db.execute("SELECT count(*) AS cnt FROM parent_chunks").fetchone()
            return int(row["cnt"]) if row else 0

    def query_by_ids(self, parent_ids: list[str]) -> list[dict]:
        """按传入的 parent_ids 顺序回查父块，保持重排/融合后的相关性顺序。"""
        if not parent_ids:
            return []
        with connect() as db:
            rows = db.execute(
                """
                SELECT id, doc_name, category, title, section_path, page_start, content
                FROM parent_chunks
                WHERE id = ANY(%s)
                """,
                (parent_ids,),
            ).fetchall()
        by_id = {row["id"]: row for row in rows}
        ordered = []
        for pid in parent_ids:
            row = by_id.get(pid)
            if row:
                ordered.append(
                    {
                        "id": row["id"],
                        "doc_name": row["doc_name"],
                        "category": row["category"],
                        "title": row["title"],
                        "section_path": row["section_path"],
                        "page_start": row["page_start"],
                        "body": row["content"],
                        "content": row["content"],
                    }
                )
        return ordered


parent_repo = ParentChunkRepository()
