from pathlib import Path
from pydantic import BaseModel, Field

from app.core.config import settings

KB_CATEGORIES: dict[str, str] = {
    "ShopGuard电商平台售后服务与三包退换货规范手册.pdf": "platform_policy",
    "网络购买商品七日无理由退货暂行办法.pdf": "return_regulation",
    "中华人民共和国消费者权益保护法实施条例.pdf": "consumer_law",
    "快递市场管理办法.pdf": "logistics_regulation",
}

CATEGORY_LABELS: dict[str, str] = {
    "platform_policy": "平台售后规范",
    "return_regulation": "七日无理由退货办法",
    "consumer_law": "消保法实施条例",
    "logistics_regulation": "快递市场管理办法",
    "general_policy": "通用政策",
}


class ParentChunk(BaseModel):
    """存入 PostgreSQL 的父知识块，对应完整章节或条款组。"""

    id: str
    doc_name: str
    category: str
    title: str
    section_path: list[str] = Field(default_factory=list)
    page_start: int = 1
    content: str


def list_kb_pdfs() -> list[tuple[Path, str]]:
    """扫描 data/raw/kb 下的所有 PDF 文档，并映射业务分类。"""
    kb_dir = settings.root / "data" / "raw" / "kb"
    pdfs = sorted(kb_dir.glob("*.pdf"))
    return [(pdf, KB_CATEGORIES.get(pdf.name, "general_policy")) for pdf in pdfs]
