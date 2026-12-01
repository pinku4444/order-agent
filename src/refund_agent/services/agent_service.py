"""Application service: runs the graph for a request, pauses for approval, resumes after a human
decision. Used by the CLI (in-process), the worker (from the queue) and the API (via the queue)."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, Status, StatusCode, TraceFlags
from pydantic import BaseModel
from sqlalchemy import update

from refund_agent.domain.models import ApprovalStatus, RunStatus
from refund_agent.guardrails.injection import new_nonce
from refund_agent.infra.db import ApprovalRow, Database, RunRow
from refund_agent.observability.logging import get_logger
from refund_agent.observability.tracing import INPUT, KIND, OUTPUT, RUN_ID, get_tracer, to_attr
from refund_agent.services.approvals import ApprovalService
from refund_agent.services.runs import RunRepository
from refund_agent.tools.backends import EscalationQueue

log = get_logger(__name__)


class RunView(BaseModel):
    run_id: str
    status: RunStatus
    decision: dict[str, Any] | None = None
    approval_id: str | None = None
    steps: int = 0
    error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def of(cls, row: RunRow) -> RunView:
        return cls(
            run_id=row.run_id,
            status=RunStatus(row.status),
            decision=row.result,
            approval_id=row.approval_id,
            steps=row.steps,
            error=row.error,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class AgentService:
    def __init__(
        self,
        *,
        db: Database,
        runs: RunRepository,
        approvals: ApprovalService,
        escalations: EscalationQueue,
        graph: Any,
        max_steps: int,
    ) -> None:
        self.db = db
        self.runs = runs
        self.approvals = approvals
        self.escalations = escalations
        self.graph = graph
        self.max_steps = max_steps

    # ---------------------------------------------------------------- public API
    async def submit(self, message: str, idempotency_key: str | None = None) -> tuple[RunView, bool]:
        row, created = await self.runs.create(message, idempotency_key)
        return RunView.of(row), created

    async def handle(self, message: str, idempotency_key: str | None = None) -> RunView:
        """Create and execute in-process (CLI / tests)."""
        view, created = await self.submit(message, idempotency_key)
        return await self.execute(view.run_id) if created else await self.get(view.run_id)

    async def get(self, run_id: str) -> RunView:
        return RunView.of(await self.runs.get(run_id))

    async def execute(self, run_id: str, *, recover: bool = False) -> RunView:
        """Run a queued request. ``recover=True`` (a retried job after a worker crash) continues a
        run stuck in ``running`` from its last graph checkpoint instead of starting over."""
        if not await self._claim(run_id, RunStatus.QUEUED, RunStatus.RUNNING):
            row = await self.runs.get(run_id)
            if recover and row.status == RunStatus.RUNNING.value:
                return await self._recover(row)
            return RunView.of(row)  # duplicate job delivery: someone else has it
        row = await self.runs.get(run_id)
        tracer = get_tracer()
        with tracer.start_as_current_span("agent.run") as span:
            ctx = span.get_span_context()
            await self.runs.update(
                run_id, trace_id=format(ctx.trace_id, "032x"), root_span_id=format(ctx.span_id, "016x")
            )
            span.set_attributes({KIND: "AGENT", RUN_ID: run_id, INPUT: to_attr(row.message)})
            state_in = {"run_id": run_id, "customer_message": row.message, "nonce": new_nonce()}
            return await self._drive(run_id, state_in, span)

    async def decide(self, approval_id: str, *, approved: bool, approver: str, note: str = "") -> ApprovalRow:
        """Record the human decision (conditional update; a second decision raises)."""
        return await self.approvals.decide(approval_id, approved=approved, approver=approver, note=note)

    async def resume(self, run_id: str) -> RunView:
        """Continue a run whose approval has been decided. Safe to call more than once."""
        row = await self.runs.get(run_id)
        if row.approval_id is None:
            return RunView.of(row)
        approval = await self.approvals.get(row.approval_id)
        if approval.status == ApprovalStatus.PENDING.value:
            return RunView.of(row)
        if not await self._claim(run_id, RunStatus.AWAITING_APPROVAL, RunStatus.RUNNING):
            return await self.get(run_id)
        parent = self._stored_context(row)
        tracer = get_tracer()
        with tracer.start_as_current_span("agent.resume", context=parent) as span:
            span.set_attributes(
                {
                    KIND: "AGENT",
                    RUN_ID: run_id,
                    "approval.id": approval.approval_id,
                    "approval.status": approval.status,
                }
            )
            command: Command[Any] = Command(
                resume={
                    "approved": approval.status == ApprovalStatus.APPROVED.value,
                    "approver": approval.approver or "approver",
                    "note": approval.note or "",
                }
            )
            return await self._drive(run_id, command, span)

    # ---------------------------------------------------------------- internals
    async def _recover(self, row: RunRow) -> RunView:
        config = {"configurable": {"thread_id": row.run_id}}
        snap = await self.graph.aget_state(config)
        log.warning("run_recovering", run_id=row.run_id, next=list(snap.next))
        with get_tracer().start_as_current_span("agent.recover", context=self._stored_context(row)) as span:
            span.set_attributes({KIND: "AGENT", RUN_ID: row.run_id})
            if snap.next:  # continue from the last checkpoint
                return await self._drive(row.run_id, None, span)
            if snap.values.get("decision"):  # finished but the DB update was lost
                return await self._drive(row.run_id, None, span)
            state_in = {"run_id": row.run_id, "customer_message": row.message, "nonce": new_nonce()}
            return await self._drive(row.run_id, state_in, span)

    async def _drive(self, run_id: str, graph_input: Any, span: Any) -> RunView:
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": self.max_steps * 3 + 12}
        try:
            await self.graph.ainvoke(graph_input, config)
        except GraphRecursionError:
            return await self._fail_closed(
                run_id, span, "Graph recursion limit reached.", RunStatus.COMPLETED
            )
        except Exception as e:  # unexpected: never guess, hand to a person
            log.exception("run_failed", run_id=run_id)
            span.record_exception(e)
            return await self._fail_closed(
                run_id, span, f"Internal error: {type(e).__name__}", RunStatus.FAILED
            )

        snap = await self.graph.aget_state(config)
        values = snap.values
        interrupts = [i for t in snap.tasks for i in t.interrupts]
        common = {
            "injection.level": (values.get("injection") or {}).get("level", "none"),
            "agent.steps": values.get("steps", 0),
            "flags": ",".join(values.get("flags", [])),
            "tool_errors": values.get("tool_errors", 0),
        }
        if interrupts:
            approval_id = interrupts[0].value["approval_id"]
            await self.runs.update(
                run_id,
                status=RunStatus.AWAITING_APPROVAL.value,
                approval_id=approval_id,
                steps=values.get("steps", 0),
            )
            span.set_attributes(
                {
                    **common,
                    "run.status": "awaiting_approval",
                    "approval.required": True,
                    "approval.id": approval_id,
                    "run.final": False,
                }
            )
            span.set_status(Status(StatusCode.OK))
            return await self.get(run_id)

        decision = values.get("decision")
        await self.runs.update(
            run_id, status=RunStatus.COMPLETED.value, result=decision, steps=values.get("steps", 0)
        )
        span.set_attributes(
            {
                **common,
                "run.status": "completed",
                "run.final": True,
                "decision": decision["decision"] if decision else "none",
                "escalated": bool(decision and decision["decision"] == "escalated"),
                "approval.required": bool(values.get("approval_id")),
                OUTPUT: to_attr(decision),
            }
        )
        span.set_status(Status(StatusCode.OK))
        return await self.get(run_id)

    async def _fail_closed(self, run_id: str, span: Any, reason: str, status: RunStatus) -> RunView:
        row = await self.runs.get(run_id)
        await asyncio.to_thread(self.escalations.create, run_id=run_id, order_id=None, reason=reason)
        decision = {
            "decision": "escalated",
            "amount": None,
            "reason": f"{reason} A person will review.",
            "order_id": None,
        }
        await self.runs.update(run_id, status=status.value, result=decision, error=reason, steps=row.steps)
        span.set_attributes(
            {
                "run.status": status.value,
                "run.final": True,
                "decision": "escalated",
                "escalated": True,
                "error.type": reason,
            }
        )
        span.set_status(Status(StatusCode.ERROR, reason))
        return await self.get(run_id)

    async def _claim(self, run_id: str, frm: RunStatus, to: RunStatus) -> bool:
        async with self.db.session() as s:
            res = await s.execute(
                update(RunRow)
                .where(RunRow.run_id == run_id, RunRow.status == frm.value)
                .values(status=to.value)
            )
            return bool(res.rowcount == 1)  # type: ignore[attr-defined]

    @staticmethod
    def _stored_context(row: RunRow) -> Any:
        """Parent the resume span to the original root span, so a run is one trace even when the
        approval arrives hours later in another process."""
        if not (row.trace_id and row.root_span_id):
            return None
        sc = SpanContext(
            int(row.trace_id, 16),
            int(row.root_span_id, 16),
            is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
        return trace.set_span_in_context(NonRecordingSpan(sc))
