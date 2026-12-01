from __future__ import annotations

import shutil
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from datetime import date
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from refund_agent.config import Settings
from refund_agent.container import Container, build_container
from refund_agent.observability.tracing import setup_tracing
from refund_agent.seed import seed_all

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 1)
SCENARIOS = ROOT / "tests" / "scenarios"


@pytest.fixture(scope="session")
def spans() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    setup_tracing(Settings(traces_file=None, otlp_endpoint=None), extra_exporter=exporter)
    return exporter


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    for name in ("orders.seed.json", "policies.json"):
        shutil.copy(ROOT / "data" / name, data / name)
    return Settings(
        env="test",
        data_dir=data,
        var_dir=tmp_path / "var",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        checkpointer="memory",
        traces_file=None,
        otlp_endpoint=None,
        redis_url=None,
        tool_timeout_s=0.2,
        retry_initial_s=0.001,
        retry_max_s=0.005,
        llm_timeout_s=10,
    )


ContainerFactory = Callable[[BaseChatModel], AbstractAsyncContextManager[Container]]


@pytest.fixture
def make_container(settings: Settings, spans: InMemorySpanExporter) -> ContainerFactory:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def factory(model: BaseChatModel) -> AsyncIterator[Container]:
        async with build_container(settings, chat_model=model, clock=lambda: TODAY) as c:
            await seed_all(c, TODAY)
            spans.clear()
            yield c

    return factory
