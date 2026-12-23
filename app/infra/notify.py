"""数据库待发布标记 + Redis Stream，本地收件箱按工单号去重。"""

import asyncio
import logging

from redis.asyncio import Redis
from redis.exceptions import ResponseError


async def deliver(pool):
    async with Redis(host="redis", decode_responses=True) as queue:
        while True:
            try:
                try:
                    await queue.xgroup_create(
                        "tickets", "support", id="0", mkstream=True
                    )
                except ResponseError as exc:
                    if "BUSYGROUP" not in str(exc):
                        raise
                async with pool.connection() as db:
                    rows = await db.execute(
                        "SELECT id FROM tickets WHERE NOT published LIMIT 20"
                    )
                    for row in await rows.fetchall():
                        await queue.xadd("tickets", {"id": row["id"]})
                        await db.execute(
                            "UPDATE tickets SET published=true WHERE id=%s",
                            (row["id"],),
                        )
                # 单消费者重启后先重试自己尚未确认的消息
                for cursor in ("0", ">"):
                    batch = await queue.xreadgroup(
                        "support", "local", {"tickets": cursor}, count=20, block=1500
                    )
                    for _, entries in batch:
                        for key, data in entries:
                            async with pool.connection() as db:
                                await db.execute(
                                    "INSERT INTO inbox VALUES (%s) ON CONFLICT DO NOTHING",
                                    (int(data["id"]),),
                                )
                            await queue.xack("tickets", "support", key)
            except Exception:
                logging.exception("工单通知暂不可用，稍后重试")
                await asyncio.sleep(3)
