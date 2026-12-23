"""基于 thread_id 的会话并发锁（Redis 分布式锁 + Lua 原子解锁 + 本地异步回退）：
- 同一 thread_id 串行处理，防止多轮状态写竞争；
- 不同 thread_id 完全并行，解决全局 asyncio.Lock 互相阻塞问题；
- 使用唯一 token + NX PX 过期时间防死锁，Lua 脚本原子校验归属防误删。
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from redis.asyncio import Redis

logger = logging.getLogger("uvicorn.error")

UNLOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""


class SessionLockManager:
    def __init__(self, redis_host: str = "redis", ttl_ms: int = 120_000) -> None:
        self._redis_host = redis_host
        self._ttl_ms = ttl_ms
        self._redis: Redis | None = None
        self._local_locks: dict[str, asyncio.Lock] = {}

    def _get_redis(self) -> Redis:
        if self._redis is None:
            self._redis = Redis(host=self._redis_host, decode_responses=True)
        return self._redis

    def _get_local_lock(self, thread_id: str) -> asyncio.Lock:
        lock = self._local_locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._local_locks[thread_id] = lock
        return lock

    async def is_locked(self, thread_id: str) -> bool:
        try:
            return bool(await self._get_redis().exists(f"sg:lock:thread:{thread_id}"))
        except Exception:
            return self._get_local_lock(thread_id).locked()

    @asynccontextmanager
    async def acquire(self, thread_id: str, wait_timeout: float = 120.0):
        key = f"sg:lock:thread:{thread_id}"
        token = str(uuid4())
        use_redis = True
        acquired = False
        deadline = asyncio.get_running_loop().time() + wait_timeout

        try:
            r = self._get_redis()
            while asyncio.get_running_loop().time() < deadline:
                ok = await r.set(key, token, nx=True, px=self._ttl_ms)
                if ok:
                    acquired = True
                    break
                await asyncio.sleep(0.15)
        except Exception as exc:
            logger.warning("Redis 会话锁不可用，回退至进程内按 thread_id 锁: %s", exc)
            use_redis = False

        if not use_redis:
            local_lock = self._get_local_lock(thread_id)
            async with local_lock:
                yield
            return

        if not acquired:
            raise TimeoutError(f"会话 {thread_id} 并发等待超时")

        try:
            yield
        finally:
            try:
                await self._get_redis().eval(UNLOCK_LUA, 1, key, token)
            except Exception as exc:
                logger.warning("释放 Redis 会话锁失败: %s", exc)

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None


session_locks = SessionLockManager()
