"""Job queue between the API and the workers.

``ArqQueue`` (Redis) in production: the API enqueues and returns 202 immediately; any number of
worker processes execute runs. Job ids are derived from the run id, so a duplicate enqueue is a
no-op. ``InlineQueue`` runs jobs as background tasks in the API process (dev / tests)."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from refund_agent.observability.logging import get_logger
from refund_agent.services.agent_service import AgentService

log = get_logger(__name__)


class JobQueue(Protocol):
    async def enqueue_run(self, run_id: str) -> None: ...
    async def enqueue_resume(self, run_id: str) -> None: ...
    async def depth(self) -> int: ...
    async def close(self) -> None: ...


class InlineQueue:
    def __init__(self, service: AgentService) -> None:
        self.service = service
        self._tasks: set[asyncio.Task[Any]] = set()

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("inline_job_failed", error=repr(task.exception()))

    async def enqueue_run(self, run_id: str) -> None:
        self._spawn(self.service.execute(run_id))

    async def enqueue_resume(self, run_id: str) -> None:
        self._spawn(self.service.resume(run_id))

    async def depth(self) -> int:
        return len(self._tasks)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        await self.drain()


class ArqQueue:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    @classmethod
    async def connect(cls, redis_url: str) -> ArqQueue:
        from arq import create_pool
        from arq.connections import RedisSettings

        return cls(await create_pool(RedisSettings.from_dsn(redis_url)))

    async def enqueue_run(self, run_id: str) -> None:
        await self.pool.enqueue_job("run_agent", run_id, _job_id=f"run:{run_id}")

    async def enqueue_resume(self, run_id: str) -> None:
        await self.pool.enqueue_job("resume_run", run_id, _job_id=f"resume:{run_id}")

    async def depth(self) -> int:
        from arq.constants import default_queue_name

        return int(await self.pool.zcard(default_queue_name))

    async def close(self) -> None:
        await self.pool.aclose()
