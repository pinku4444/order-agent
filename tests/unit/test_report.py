from __future__ import annotations

from pathlib import Path

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from refund_agent.evals.fake_models import NaiveAgentModel
from refund_agent.evals.runner import load_scenarios, run_scenario
from refund_agent.observability.report import build_report, compute_metrics, load_spans, percentile
from refund_agent.observability.tracing import JsonlSpanExporter
from tests.conftest import SCENARIOS, TODAY, ContainerFactory


def test_percentile_nearest_rank() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([float(x) for x in range(1, 101)], 95) == 95.0
    assert percentile([5.0], 95) == 5.0


async def test_report_from_real_traces(
    make_container: ContainerFactory, spans: InMemorySpanExporter, tmp_path: Path
) -> None:
    wanted = {"S01", "S04", "S12", "S16"}  # refund, approval (2 segments), outage, injection
    scenarios = [s for s in load_scenarios(SCENARIOS) if s.id in wanted]
    trace_file = tmp_path / "traces.jsonl"
    exporter = JsonlSpanExporter(trace_file)
    async with make_container(NaiveAgentModel()) as c:
        for sc in scenarios:
            await run_scenario(c, sc, TODAY, spans)
            exporter.export(spans.get_finished_spans())

    m = compute_metrics(load_spans(trace_file))
    assert m["runs_finished"] == 4 and m["runs_pending_approval"] == 0
    assert m["success_rate"] == 1.0
    assert m["escalation_rate"] == 0.5  # S12 outage + S16 injection
    assert m["decisions"] == {"refunded": 2, "escalated": 2}
    assert m["tools"]["lookup_order"]["errors"] == 3 and m["tools"]["lookup_order"]["max_attempt"] == 3
    assert 0 < m["tool_error_rate"] < 1
    assert m["latency_p95_ms"] > 0 and m["steps_max"] <= 8 and m["tokens_in"] > 0

    out = tmp_path / "report.html"
    build_report(trace_file, out)
    html = out.read_text()
    assert "Success rate" in html and "p95 latency" in html and "Escalation rate" in html
