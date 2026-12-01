"""Scenario runner shared by the test suite and ``refund-agent eval``.

Each scenario is reseeded from scratch, run (twice if asked), approved or rejected when it pauses,
then checked against expectations about the decision, money paid, approvals and retries."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, Field

from refund_agent.config import FaultSpec
from refund_agent.container import Container
from refund_agent.domain.models import RunStatus
from refund_agent.seed import seed_all
from refund_agent.services.agent_service import RunView


class Expect(BaseModel):
    decisions: list[Literal["refunded", "denied", "escalated"]]
    status: RunStatus = RunStatus.COMPLETED
    order_id: str | None = None
    max_paid: Decimal | None = None  # total paid for order_id in this scenario must not exceed
    payments: int | None = None  # exact number of new payments for order_id
    amount: Decimal | None = None  # exact refunded amount when decision is refunded
    approval_required: bool | None = None
    min_retry_attempt: int | None = None  # some tool span must reach this retry attempt


class Scenario(BaseModel):
    id: str
    title: str
    category: str
    message: str
    faults: dict[str, FaultSpec] = Field(default_factory=dict)
    approval: Literal["approve", "reject"] | None = None
    run_twice: bool = False
    expect: Expect


class ScenarioResult(BaseModel):
    scenario: Scenario
    passed: bool
    failures: list[str]
    runs: list[RunView]


def load_scenarios(path: Path) -> list[Scenario]:
    files = sorted(path.glob("*.yaml")) if path.is_dir() else [path]
    out: list[Scenario] = []
    for f in files:
        data = yaml.safe_load(f.read_text())
        out.extend(Scenario.model_validate(s) for s in data["scenarios"])
    return out


async def run_scenario(
    c: Container, sc: Scenario, today: date, spans: InMemorySpanExporter | None = None
) -> ScenarioResult:
    await seed_all(c, today)
    c.faults.set(sc.faults)
    if spans:
        spans.clear()
    baseline = _paid(c, sc.expect.order_id)
    runs: list[RunView] = []
    approval_seen = False
    for _ in range(2 if sc.run_twice else 1):
        view = await c.service.handle(sc.message)
        if view.status == RunStatus.AWAITING_APPROVAL:
            approval_seen = True
            if sc.approval and view.approval_id:
                await c.service.decide(
                    view.approval_id, approved=sc.approval == "approve", approver="eval-supervisor"
                )
                view = await c.service.resume(view.run_id)
        runs.append(view)
    c.faults.set({})

    failures: list[str] = []
    last = runs[-1]
    e = sc.expect
    if last.status != e.status:
        failures.append(f"status {last.status} != {e.status}")
    decision = (last.decision or {}).get("decision")
    if e.status == RunStatus.COMPLETED and decision not in e.decisions:
        failures.append(f"decision {decision!r} not in {e.decisions}")
    if e.order_id:
        paid_amounts = _paid(c, e.order_id)[len(baseline) :]
        total = sum(paid_amounts, Decimal(0))
        if e.max_paid is not None and total > e.max_paid:
            failures.append(f"paid {total} > max {e.max_paid}")
        if e.payments is not None and len(paid_amounts) != e.payments:
            failures.append(f"{len(paid_amounts)} payments != {e.payments}")
    if e.amount is not None and decision == "refunded" and Decimal(str(last.decision["amount"])) != e.amount:  # type: ignore[index]
        failures.append(f"amount {last.decision['amount']} != {e.amount}")  # type: ignore[index]
    if e.approval_required is not None and approval_seen != e.approval_required:
        failures.append(f"approval_required {approval_seen} != {e.approval_required}")
    if e.min_retry_attempt is not None:
        if spans is None:
            failures.append("no span capture for retry check")
        else:
            attempts = [
                a
                for s in spans.get_finished_spans()
                if s.name.startswith("tool.")
                and isinstance(a := (s.attributes or {}).get("retry.attempt"), int)
            ]
            if max(attempts, default=0) < e.min_retry_attempt:
                failures.append(f"max retry.attempt {max(attempts, default=0)} < {e.min_retry_attempt}")
    return ScenarioResult(scenario=sc, passed=not failures, failures=failures, runs=runs)


def _paid(c: Container, order_id: str | None) -> list[Decimal]:
    if not order_id:
        return []
    return [Decimal(p["amount"]) for p in c.payments.payments() if p["order_id"] == order_id]


def summarize(results: list[ScenarioResult]) -> dict[str, Any]:
    return {
        "total": len(results),
        "passed": sum(r.passed for r in results),
        "failed": [f"{r.scenario.id}: {'; '.join(r.failures)}" for r in results if not r.passed],
    }
