"""Bounded retries with timeouts, one span per attempt, and fault injection for testing.

Only transient failures are retried (timeouts, unavailable services). Business outcomes such as
"order not found" are normal results, and programming errors are never retried. When attempts run
out we raise ``ToolExhausted``; the graph turns that into an escalation, never a guess."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from opentelemetry.trace import Status, StatusCode
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from refund_agent.config import FaultSpec, Settings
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
from refund_agent.tools.backends import PaymentError

T = TypeVar("T")


class ToolTimeout(Exception):
    pass


class ToolUnavailable(Exception):
    pass


class ToolExhausted(Exception):
    def __init__(self, tool: str, attempts: int, last_error: BaseException | None) -> None:
        super().__init__(
            f"{tool} failed after {attempts} attempts: {type(last_error).__name__}: {last_error}"
        )
        self.tool = tool
        self.attempts = attempts
        self.last_error = last_error


TRANSIENT: tuple[type[BaseException], ...] = (ToolTimeout, ToolUnavailable, PaymentError)


class FaultInjector:
    """Injects failures per tool. ``flaky`` fails the first N attempts of each run, then recovers."""

    def __init__(self, specs: dict[str, FaultSpec] | None = None) -> None:
        self.specs: dict[str, FaultSpec] = dict(specs or {})
        self._counts: defaultdict[tuple[str, str], int] = defaultdict(int)

    def set(self, specs: dict[str, FaultSpec]) -> None:
        self.specs = dict(specs)
        self._counts.clear()

    async def before_call(self, tool: str, run_id: str, timeout_s: float) -> None:
        spec = self.specs.get(tool)
        if spec is None:
            return
        if spec.latency_s:
            await asyncio.sleep(spec.latency_s)
        if spec.mode == "timeout":
            await asyncio.sleep(timeout_s + 5)  # outlives the timeout -> TimeoutError
        elif spec.mode == "error":
            raise ToolUnavailable(f"{tool} unavailable (injected outage)")
        elif spec.mode == "flaky":
            self._counts[(run_id, tool)] += 1
            if self._counts[(run_id, tool)] <= spec.fail_times:
                raise ToolUnavailable(f"{tool} transient failure (injected)")


class ResilientCaller:
    def __init__(self, settings: Settings, faults: FaultInjector) -> None:
        self.settings = settings
        self.faults = faults

    async def call(
        self,
        tool: str,
        fn: Callable[[], Awaitable[T]],
        *,
        run_id: str,
        args: dict[str, Any],
        timeout_s: float | None = None,
        max_attempts: int | None = None,
    ) -> T:
        timeout = timeout_s or self.settings.tool_timeout_s
        attempts = max_attempts or self.settings.tool_max_attempts
        tracer = get_tracer()
        last_error: BaseException | None = None
        attempt_no = 0

        async def one_attempt() -> T:
            nonlocal last_error, attempt_no
            attempt_no += 1
            with tracer.start_as_current_span(f"tool.{tool}", record_exception=False) as span:
                span.set_attributes(
                    {
                        KIND: "TOOL",
                        "tool.name": tool,
                        RUN_ID: run_id,
                        RETRY_ATTEMPT: attempt_no,
                        INPUT: to_attr(args),
                    }
                )
                t0 = time.perf_counter()

                async def guarded() -> T:
                    await self.faults.before_call(tool, run_id, timeout)
                    return await fn()

                try:
                    result = await asyncio.wait_for(guarded(), timeout=timeout)
                except TimeoutError as e:
                    last_error = ToolTimeout(f"{tool} timed out after {timeout}s")
                    self._fail(span, last_error, t0)
                    raise last_error from e
                except Exception as e:
                    last_error = e
                    self._fail(span, e, t0)
                    raise
                span.set_attribute(LATENCY_MS, round((time.perf_counter() - t0) * 1000, 2))
                span.set_attribute(OUTPUT, to_attr(result))
                span.set_status(Status(StatusCode.OK))
                return result

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(attempts),
                wait=wait_exponential_jitter(
                    multiplier=self.settings.retry_initial_s,
                    max=self.settings.retry_max_s,
                    jitter=self.settings.retry_initial_s,
                ),
                retry=retry_if_exception_type(TRANSIENT),
                reraise=False,
            ):
                with attempt:
                    return await one_attempt()
        except RetryError as e:
            raise ToolExhausted(tool, attempt_no, last_error) from e
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _fail(span: Any, err: BaseException, t0: float) -> None:
        span.set_attribute(LATENCY_MS, round((time.perf_counter() - t0) * 1000, 2))
        span.set_attribute("error.type", type(err).__name__)
        span.set_attribute("error.message", to_attr(str(err), 500))
        span.set_status(Status(StatusCode.ERROR, type(err).__name__))
