"""ShopGuard RAG 知识库构建流水线：
PDF 文档解析 -> 结构化 Markdown -> Markdown 标题父块切分 -> 递归子块切分
-> 本地 Ollama 稠密向量化 + Milvus 内置中文 BM25 稀疏向量 -> PostgreSQL 父块入库。
"""

import hashlib
import logging
import re
import threading
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pymilvus import DataType, Function, FunctionType, MilvusClient
from pypdf import PdfReader

from app.core.config import settings
from app.rag.models import ParentChunk, list_kb_pdfs
from app.rag.repository import parent_repo

logger = logging.getLogger("uvicorn.error")

MAX_PARENT_CHARS = 1150
CHILD_CHUNK_SIZE = 320
CHILD_CHUNK_OVERLAP = 50
EMBED_BATCH_SIZE = 16

client: MilvusClient | None = None
collection_name: str = ""
init_lock = threading.Lock()


def compute_collection_name() -> str:
    """根据 PDF 文件指纹和嵌入模型计算集合名，文档变更时自动重建。"""
    h = hashlib.sha256()
    for pdf, cat in list_kb_pdfs():
        h.update(pdf.name.encode("utf-8"))
        h.update(cat.encode("utf-8"))
        h.update(pdf.read_bytes())
    h.update(f"{settings.embed_model}:{settings.embed_dimensions}:v2".encode("utf-8"))
    return "shopguard_kb_" + h.hexdigest()[:10]


def embed(texts: list[str]) -> list[list[float]]:
    """通过本地 Ollama 计算稠密向量（CPU 模式避免本机 GPU 冷启动超时）。"""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        r = httpx.post(
            settings.ollama.rstrip("/") + "/api/embed",
            json={
                "model": settings.embed_model,
                "input": batch,
                "options": {"num_gpu": 0, "num_ctx": 2048},
            },
            timeout=120,
        )
        r.raise_for_status()
        embs = r.json()["embeddings"]
        for v in embs:
            vectors.append(v[: settings.embed_dimensions])
    return vectors


def pdf_to_markdown(pdf_path: Path) -> str:
    """使用 pypdf 逐页抽取 PDF 文本，并转为带页码标记和章节层级的 Markdown。"""
    reader = PdfReader(str(pdf_path))
    lines: list[str] = []
    doc_stem = pdf_path.stem
    for page_idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        lines.append(f"<!-- PAGE:{page_idx} -->")
        for raw_line in raw.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            # 跳过纯页码或顶部副标题元信息行
            if re.fullmatch(r"\d+", line):
                continue
            if page_idx == 1 and (line == doc_stem or line.startswith("来源：") or line.startswith("版本：")):
                continue
            # 识别章/节标题转为 Markdown 标题
            if re.match(r"^第[一二三四五六七八九十百]+章\s*", line):
                lines.append(f"# {line}")
            elif re.match(r"^(第[一二三四五六七八九十百]+节|\d+\.\d+)\s*", line):
                lines.append(f"## {line}")
            else:
                lines.append(line)
    return "\n".join(lines)


def _extract_page_start(text: str, default_page: int = 1) -> tuple[int, str]:
    """提取块中首个页码注释并清理全部页码标记。"""
    matches = re.findall(r"<!-- PAGE:(\d+) -->", text)
    page = int(matches[0]) if matches else default_page
    cleaned = re.sub(r"\s*<!-- PAGE:\d+ -->\s*", "\n", text).strip()
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    return page, cleaned


def _split_long_section_by_articles(
    content: str, base_path: list[str], default_page: int
) -> list[tuple[list[str], int, str]]:
    """对过长的法规章节按条文（第X条）分组，保证每个父块语义完整且长度可控。"""
    if len(re.sub(r"<!-- PAGE:\d+ -->", "", content)) <= MAX_PARENT_CHARS:
        page, cleaned = _extract_page_start(content, default_page)
        return [(base_path, page, cleaned)] if cleaned else []

    # 按 "第X条" 切分条文块（保留条文号）
    parts = re.split(r"(?=第[一二三四五六七八九十百零两]+条\b)", content)
    groups: list[tuple[list[str], int, str]] = []
    buf = ""
    buf_articles: list[str] = []
    cur_page = default_page

    def flush():
        nonlocal buf, buf_articles, cur_page
        if not buf.strip():
            return
        page, cleaned = _extract_page_start(buf, cur_page)
        cur_page = page
        if cleaned:
            label = (
                f"{buf_articles[0]}–{buf_articles[-1]}"
                if len(buf_articles) >= 2
                else (buf_articles[0] if buf_articles else "正文")
            )
            groups.append((base_path + [label], page, cleaned))
        buf = ""
        buf_articles = []

    for part in parts:
        if not part.strip():
            continue
        m = re.match(r"(第[一二三四五六七八九十百零两]+条)", part.strip())
        clean_len = len(re.sub(r"<!-- PAGE:\d+ -->", "", part))
        buf_len = len(re.sub(r"<!-- PAGE:\d+ -->", "", buf))
        if buf and buf_len + clean_len > MAX_PARENT_CHARS:
            flush()
        buf += ("\n" if buf else "") + part
        if m:
            buf_articles.append(m.group(1))
        # 更新追踪页码
        pages = re.findall(r"<!-- PAGE:(\d+) -->", part)
        if pages:
            cur_page = int(pages[-1])
    flush()
    return groups


def chunk_pdf(pdf_path: Path, category: str) -> tuple[list[ParentChunk], list[dict]]:
    """单份 PDF 执行：PDF 解析 -> Markdown 标题父块切分 -> 递归子块切分。"""
    markdown = pdf_to_markdown(pdf_path)
    doc_name = pdf_path.name
    doc_stem = pdf_path.stem

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=True,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", ";", "，", ","],
        keep_separator="end",
    )

    sections = header_splitter.split_text(markdown)
    parents: list[ParentChunk] = []
    children_rows: list[dict] = []
    last_page = 1

    for sec_idx, sec in enumerate(sections):
        base_path = [v.strip() for v in sec.metadata.values() if v.strip()]
        if not base_path:
            base_path = [doc_stem, "总览"]
        # 追踪跨节页码
        pages_in_sec = re.findall(r"<!-- PAGE:(\d+) -->", sec.page_content)
        sec_page = int(pages_in_sec[0]) if pages_in_sec else last_page

        sub_sections = _split_long_section_by_articles(
            sec.page_content, base_path, sec_page
        )
        if pages_in_sec:
            last_page = int(pages_in_sec[-1])

        for sub_idx, (sec_path, page_start, clean_text) in enumerate(sub_sections):
            if len(clean_text) < 15:
                continue
            pid = str(uuid5(NAMESPACE_URL, f"{doc_name}:{sec_idx}:{sub_idx}:{sec_path}"))
            title = f"{doc_stem} · {' / '.join(sec_path)}"
            parent = ParentChunk(
                id=pid,
                doc_name=doc_name,
                category=category,
                title=title,
                section_path=sec_path,
                page_start=page_start,
                content=clean_text,
            )
            parents.append(parent)

            # 递归切分子块，并将文档名与章节路径拼到子块正文中增强检索语义
            sub_texts = child_splitter.split_text(clean_text)
            prefix = f"{doc_stem} {' '.join(sec_path)}\n"
            for child_text in sub_texts:
                enriched = (prefix + child_text).strip()[:4000]
                children_rows.append(
                    {
                        "parent_id": pid,
                        "doc_name": doc_name,
                        "category": category,
                        "title": title[:250],
                        "page_start": page_start,
                        "content": enriched,
                    }
                )

    return parents, children_rows


def build_all_chunks() -> tuple[list[ParentChunk], list[dict]]:
    """解析 data/raw/kb 下所有 PDF 并汇总父块与子块。"""
    all_parents: list[ParentChunk] = []
    all_children: list[dict] = []
    for pdf_path, category in list_kb_pdfs():
        parents, children = chunk_pdf(pdf_path, category)
        all_parents.extend(parents)
        all_children.extend(children)
    for idx, row in enumerate(all_children, start=1):
        row["id"] = idx
    return all_parents, all_children


def initialize(force: bool = False) -> dict:
    """线程安全初始化知识库；文档未变化且双库完整时直接复用已有集合。"""
    with init_lock:
        if client is not None and not force:
            return {"collection": collection_name, "rebuilt": False}
        return build_index(force=force)


def build_index(force: bool = False) -> dict:
    global client, collection_name

    name = compute_collection_name()
    parents, rows = build_all_chunks()
    if not parents or not rows:
        raise RuntimeError("data/raw/kb 目录下未找到可解析的 PDF 知识库文档")

    c = MilvusClient(uri=settings.milvus, timeout=15)
    exists = c.has_collection(name)

    if exists and not force:
        c.load_collection(name)
        milvus_count = c.query(
            collection_name=name,
            filter="",
            output_fields=["count(*)"],
            consistency_level="Strong",
            timeout=15,
        )[0]["count(*)"]
        pg_count = parent_repo.count()
        if milvus_count == len(rows) and pg_count == len(parents):
            client = c
            collection_name = name
            logger.info(
                "复用已有知识库集合 %s（父块 %d，子块 %d）",
                name,
                pg_count,
                milvus_count,
            )
            return {
                "collection": name,
                "parents": pg_count,
                "children": milvus_count,
                "rebuilt": False,
            }

    if exists:
        c.drop_collection(name)

    logger.info(
        "开始构建 PDF 父子分块知识库 %s：父块 %d，子块 %d",
        name,
        len(parents),
        len(rows),
    )
    vectors = embed([r["content"] for r in rows])
    dim = len(vectors[0])

    schema = c.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("parent_id", DataType.VARCHAR, max_length=64)
    schema.add_field("doc_name", DataType.VARCHAR, max_length=256)
    schema.add_field("category", DataType.VARCHAR, max_length=64)
    schema.add_field("title", DataType.VARCHAR, max_length=256)
    schema.add_field("page_start", DataType.INT64)
    schema.add_field(
        "content",
        DataType.VARCHAR,
        max_length=4096,
        enable_analyzer=True,
        analyzer_params={"type": "chinese"},
    )
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="bm25_fn",
            input_field_names=["content"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )
    )

    indexes = c.prepare_index_params()
    indexes.add_index(
        field_name="dense",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    indexes.add_index(
        field_name="sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )
    c.create_collection(name, schema=schema, index_params=indexes)
    c.load_collection(name)

    # 分批写入 Milvus 子块
    payload = [dict(row, dense=vec) for row, vec in zip(rows, vectors)]
    for i in range(0, len(payload), 64):
        c.upsert(name, payload[i : i + 64])

    # 写入 PostgreSQL 父块
    parent_repo.replace_all(parents)

    client = c
    collection_name = name
    logger.info(
        "知识库构建完成：%s（PDF %d 份，父块 %d，子块 %d，向量维度 %d）",
        name,
        len(list_kb_pdfs()),
        len(parents),
        len(rows),
        dim,
    )
    return {
        "collection": name,
        "parents": len(parents),
        "children": len(rows),
        "dim": dim,
        "rebuilt": True,
    }
