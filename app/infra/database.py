import psycopg
from psycopg.rows import dict_row

from app.core.config import settings


def connect():
    return psycopg.connect(settings.dsn, row_factory=dict_row)


def setup():
    with connect() as db:
        db.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id text PRIMARY KEY,
            buyer int NOT NULL,
            product text,
            amount numeric(10,2),
            status text,
            logistics text
        );
        INSERT INTO orders VALUES
          ('SG1001',1,'降噪耳机',399,'已签收','前台代收'),
          ('SG1002',1,'机械键盘',269,'运输中','已到达苏州分拨中心'),
          ('SG1003',1,'便携音箱',159,'待发货','仓库正在备货'),
          ('SG9999',2,'其他用户商品',99,'已发货','不可见')
        ON CONFLICT DO NOTHING;

        CREATE TABLE IF NOT EXISTS tickets (
            id serial PRIMARY KEY,
            order_id text REFERENCES orders(id),
            reason text,
            status text DEFAULT '待处理',
            published boolean DEFAULT false,
            created_at timestamptz DEFAULT now()
        );
        CREATE UNIQUE INDEX IF NOT EXISTS one_open
            ON tickets(order_id) WHERE status='待处理';

        CREATE TABLE IF NOT EXISTS inbox (
            ticket_id int PRIMARY KEY,
            received_at timestamptz DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS parent_chunks (
            id text PRIMARY KEY,
            doc_name text NOT NULL,
            category text NOT NULL,
            title text NOT NULL,
            section_path text[] NOT NULL,
            page_start int NOT NULL DEFAULT 1,
            content text NOT NULL,
            created_at timestamptz DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_parent_chunks_category
            ON parent_chunks(category);

        CREATE TABLE IF NOT EXISTS chat_threads (
            id text PRIMARY KEY,
            buyer int NOT NULL,
            title text NOT NULL,
            created_at timestamptz DEFAULT now(),
            updated_at timestamptz DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_chat_threads_buyer_updated
            ON chat_threads(buyer, updated_at DESC);
        """)
