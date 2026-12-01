"""LLM gateway: caps concurrent model calls (backpressure), applies timeouts and bounded retries,
and records one span per model call with token counts.

With Redis configured the cap is global across all workers (a lease-based semaphore in a sorted
set, so a crashed worker's slot expires). Without Redis it is a per-process asyncio semaphore."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from opentelemetry.trace import Status, StatusCode
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from refund_agent.config import Settings
from refund_agent.observability.tracing import (
    INPUT,
    KIND,
    LATENCY_MS,
    OUTPUT,
    RETRY_ATTEMPT,
    RUN_ID,
    get_tracer,
    to_attr,
)


class LLMUnavailable(Exception):
    pass


TRANSIENT_LLM: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    httpx.TransportError,
    LLMUnavailable,
)

_ACQUIRE_LUA = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[2]) then
  redis.call('ZADD', KEYS[1], ARGV[3], ARGV[4])
  return 1
end
return 0
"""


class ConcurrencyLimiter:
    def __init__(
        self, limit: int, redis: Any | None = None, key: str = "ra:llm:slots", lease_s: int = 300
    ) -> None:
        self.limit = limit
        self.redis = redis
        self.key = key
        self.lease_s = lease_s
        self._local = asyncio.Semaphore(limit)

    @contextlib.asynccontextmanager
    async def slot(self) -> AsyncIterator[float]:
        """Yields seconds spent waiting for a slot."""
        t0 = time.perf_counter()
        if self.redis is None:
            async with self._local:
                yield time.perf_counter() - t0
            return
        token = uuid.uuid4().hex
        delay = 0.05
        while True:
            now = time.time()
            ok = await self.redis.eval(_ACQUIRE_LUA, 1, self.key, now, self.limit, now + self.lease_s, token)
            if ok == 1:
                break
            await asyncio.sleep(delay)
            delay = min(delay * 2, 1.0)
        try:
            yield time.perf_counter() - t0
        finally:
            await self.redis.zrem(self.key, token)


class LLMGateway:
    def __init__(self, model: BaseChatModel, settings: Settings, limiter: ConcurrencyLimiter) -> None:
        self.model = model
        self.settings = settings
        self.limiter = limiter

    async def invoke(
        self, messages: Sequence[BaseMessage], *, tools: Sequence[Any] | None, run_id: str, step: int
    ) -> AIMessage:
        runnable: Any = self.model.bind_tools(list(tools)) if tools else self.model
        tracer = get_tracer()
        attempt_no = 0

        async def one_attempt() -> AIMessage:
            nonlocal attempt_no
            attempt_no += 1
            with tracer.start_as_current_span("llm.chat", record_exception=False) as span:
                span.set_attributes(
                    {
                        KIND: "LLM",
                        RUN_ID: run_id,
                        "agent.step": step,
                        RETRY_ATTEMPT: attempt_no,
                        "llm.model_name": self.settings.llm_model,
                        "gen_ai.request.model": self.settings.llm_model,
                        "gen_ai.system": self.settings.llm_provider,
                        INPUT: to_attr(
                            [m.model_dump(include={"type", "content", "tool_calls"}) for m in messages]
                        ),
                    }
                )
                async with self.limiter.slot() as waited:
                    span.set_attribute("llm.queue_wait_ms", round(waited * 1000, 2))
                    t0 = time.perf_counter()
                    try:
                        msg = await asyncio.wait_for(
                            runnable.ainvoke(list(messages)), self.settings.llm_timeout_s
                        )
                    except Exception as e:
                        span.set_attribute(LATENCY_MS, round((time.perf_counter() - t0) * 1000, 2))
                        span.set_attribute("error.type", type(e).__name__)
                        span.set_status(Status(StatusCode.ERROR, type(e).__name__))
                        raise
                latency = round((time.perf_counter() - t0) * 1000, 2)
                usage = getattr(msg, "usage_metadata", None) or {}
                span.set_attributes(
                    {
                        LATENCY_MS: latency,
                        "llm.token_count.prompt": int(usage.get("input_tokens", 0)),
                        "llm.token_count.completion": int(usage.get("output_tokens", 0)),
                        "llm.token_count.total": int(usage.get("total_tokens", 0)),
                        "gen_ai.usage.input_tokens": int(usage.get("input_tokens", 0)),
                        "gen_ai.usage.output_tokens": int(usage.get("output_tokens", 0)),
                        OUTPUT: to_attr(
                            {"content": msg.content, "tool_calls": getattr(msg, "tool_calls", [])}
                        ),
                    }
                )
                span.set_status(Status(StatusCode.OK))
                if not isinstance(msg, AIMessage):
                    msg = AIMessage(content=str(msg.content))
                return msg

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self.settings.llm_max_attempts),
                wait=wait_exponential_jitter(
                    multiplier=self.settings.retry_initial_s,
                    max=self.settings.retry_max_s,
                    jitter=self.settings.retry_initial_s,
                ),
                retry=retry_if_exception_type(TRANSIENT_LLM),
                reraise=False,
            ):
                with attempt:
                    return await one_attempt()
        except RetryError as e:
            raise LLMUnavailable(
                f"model unavailable after {attempt_no} attempts: {e.last_attempt.exception()}"
            ) from e
        raise AssertionError("unreachable")  # pragma: no cover
