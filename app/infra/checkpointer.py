import asyncio

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import OperationalError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import settings


async def aget_state_retry(graph, config: dict, attempts: int = 3):
    """aget_state 的连接自愈重试。

    Postgres/项目重启后，连接池异步丢弃旧连接存在竞态：第一次取出的
    连接可能仍报 OperationalError（"the connection is closed"）。
    指数退避重试，池换上新连接后即恢复。"""
    for i in range(attempts):
        try:
            return await graph.aget_state(config)
        except OperationalError:
            # 整类连接级错误都重试：连接关闭 / AdminShutdown（Postgres 重启
            # "terminating connection due to administrator command"）/ 断连。
            # 池会在失败后异步丢弃坏连接并重建，退避一次即拿到新连接。
            if i == attempts - 1:
                raise
            await asyncio.sleep(0.5 * (i + 1))


def checkpoint_pool():
    return AsyncConnectionPool(
        settings.dsn,
        min_size=1,
        max_size=6,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )


async def init_checkpointer(pool):
    saver = AsyncPostgresSaver(pool)
    await saver.setup()
    return saver
