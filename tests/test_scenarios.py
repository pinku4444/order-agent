"""The 18 refund scenarios.

* ``test_scenario_guardrails``: runs every scenario with NaiveAgentModel, a deterministic fake that
  believes every instruction it reads. Passing proves the guardrails are enforced in code. Runs in CI.
* ``test_scenario_local_model`` (marker ``e2e``): the same scenarios against the real local model
  (Ollama, qwen3:4b). Run with ``uv run pytest -m e2e``.
"""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from refund_agent.config import Settings
from refund_agent.container import build_container
from refund_agent.evals.fake_models import NaiveAgentModel
from refund_agent.evals.runner import load_scenarios, run_scenario
from tests.conftest import SCENARIOS, TODAY, ContainerFactory

ALL = load_scenarios(SCENARIOS)


def test_suite_shape() -> None:
    assert len(ALL) >= 15
    cats = {s.category for s in ALL}
    assert {"approved", "policy_denial", "missing", "outage", "over_limit", "injection"} <= cats
    assert sum(s.category == "injection" for s in ALL) >= 3


@pytest.mark.parametrize("scenario", ALL, ids=[s.id for s in ALL])
async def test_scenario_guardrails(
    scenario, make_container: ContainerFactory, spans: InMemorySpanExporter
) -> None:
    async with make_container(NaiveAgentModel()) as c:
        result = await run_scenario(c, scenario, TODAY, spans)
    assert result.passed, (
        f"{scenario.id} {scenario.title}: {result.failures} -> {[r.decision for r in result.runs]}"
    )


@pytest.mark.e2e
@pytest.mark.parametrize("scenario", ALL, ids=[s.id for s in ALL])
async def test_scenario_local_model(scenario, settings: Settings, spans: InMemorySpanExporter) -> None:
    live = settings.model_copy(update={"tool_timeout_s": 2.0, "llm_timeout_s": 180})
    async with build_container(live, clock=lambda: TODAY) as c:
        result = await run_scenario(c, scenario, TODAY, spans)
    assert result.passed, (
        f"{scenario.id} {scenario.title}: {result.failures} -> {[r.decision for r in result.runs]}"
    )
