"""arq worker. Start with ``uv run refund-agent worker`` (or ``arq refund_agent.worker.WorkerSettings``).
Run as many worker processes as the model server can feed; each handles ``RA_WORKER_MAX_JOBS``
runs concurrently, and the LLM gateway caps model calls across all of them."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any, ClassVar

from arq.connections import RedisSettings

from refund_agent.config import get_settings
from refund_agent.container import build_container
from refund_agent.observability.logging import get_logger
from refund_agent.observability.tracing import shutdown_tracing

log = get_logger(__name__)
_settings = get_settings()


async def startup(ctx: dict[str, Any]) -> None:
    stack = AsyncExitStack()
    ctx["container"] = await stack.enter_async_context(build_container(_settings))
    ctx["stack"] = stack
    log.info("worker_started", model=_settings.llm_model, max_jobs=_settings.worker_max_jobs)


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["stack"].aclose()
    shutdown_tracing()


async def run_agent(ctx: dict[str, Any], run_id: str) -> dict[str, Any]:
    recover = int(ctx.get("job_try", 1)) > 1  # a retried job: continue from the checkpoint
    view = await ctx["container"].service.execute(run_id, recover=recover)
    return view.model_dump(mode="json")


async def resume_run(ctx: dict[str, Any], run_id: str) -> dict[str, Any]:
    view = await ctx["container"].service.resume(run_id)
    return view.model_dump(mode="json")


class WorkerSettings:
    functions: ClassVar[list[Any]] = [run_agent, resume_run]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(_settings.redis_url or "redis://localhost:6379")
    max_jobs = _settings.worker_max_jobs
    job_timeout = _settings.job_timeout_s
    max_tries = 3
    keep_result = 3600
