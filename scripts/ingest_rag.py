"""手动触发全量重建 PDF 父子分块知识库（PostgreSQL + Milvus）。"""

import argparse

from app.infra.database import setup
from app.rag import pipeline


def main():
    parser = argparse.ArgumentParser(description="构建 ShopGuard PDF 知识库")
    parser.add_argument("--force", action="store_true", help="强制重建 Milvus 集合与父块表")
    args = parser.parse_args()

    setup()
    info = pipeline.initialize(force=args.force)
    print("知识库同步完成:", info)
    if pipeline.client:
        pipeline.client.close()


if __name__ == "__main__":
    main()
