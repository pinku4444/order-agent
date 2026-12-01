"""LangGraph nodes. The model chooses tools; these nodes decide where control goes, and the
money-moving rules live in code (PolicyGate, RefundService), not in the prompt."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from opentelemetry.trace import Status, StatusCode
from pydantic import ValidationError

from refund_agent.config import Settings
from refund_agent.domain.models import (
    EscalateArgs,
    LookupOrderArgs,
    OrderView,
    RefundDecision,
    SearchPolicyArgs,
)
from refund_agent.graph.prompts import NEXT_DENY, REPAIR_PROMPT, SYSTEM_PROMPT
from refund_agent.graph.state import AgentState
from refund_agent.graph.tool_specs import (
    ALLOWED_TOOLS,
    TOOL_ARGS,
    IssueRefundToolArgs,
    SubmitDecisionArgs,
    tool_schemas,
)
from refund_agent.guardrails import injection
from refund_agent.guardrails.policy_gate import GateOutcome, PolicyGate
from refund_agent.llm.gateway import LLMGateway, LLMUnavailable
from refund_agent.observability.tracing import KIND, RUN_ID, get_tracer, to_attr
from refund_agent.resilience.retry import ResilientCaller, ToolExhausted
from refund_agent.services.approvals import ApprovalService
from refund_agent.services.refunds import RefundService
from refund_agent.tools.backends import EscalationQueue, OrderNotFound, OrderRepository, PolicyRetriever


@dataclass
class Deps:
    settings: Settings
    orders: OrderRepository
    policy: PolicyRetriever
    refunds: RefundService
    approvals: ApprovalService
    escalations: EscalationQueue
    gate: PolicyGate
    caller: ResilientCaller
    llm: LLMGateway


class _StopBatch(Exception):
    """Stop processing the remaining tool calls in this model turn."""


class AgentNodes:
    def __init__(self, deps: Deps) -> None:
        self.d = deps
        self.s = deps.settings
        self.all_tools = tool_schemas()
        self.decision_only = tool_schemas(["submit_decision"])

    # ------------------------------------------------------------------ guard_input
    async def guard_input(self, state: AgentState) -> dict[str, Any]:
        text = state["customer_message"]
        report = injection.scan(text)
        order_id = injection.extract_order_id(text)
        hint = injection.extract_requested_amount(text)
        nonce = state.get("nonce") or injection.new_nonce()
        with get_tracer().start_as_current_span("guard_input") as span:
            span.set_attributes(
                {
                    KIND: "GUARDRAIL",
                    RUN_ID: state["run_id"],
                    "injection.level": report.level.value,
                    "injection.score": report.score,
                    "injection.rules": ",".join(report.rules),
                    "injection.suspected": report.level != injection.InjectionLevel.NONE,
                    "order_id.extracted": order_id or "",
                }
            )
        flags = [f"injection:{r}" for r in report.rules]
        content = injection.wrap_untrusted(text, nonce, "customer_message")
        if order_id:
            content += f"\n\nOrder id detected by the system: {order_id}"
        update: dict[str, Any] = {
            "nonce": nonce,
            "steps": 0,
            "tool_errors": 0,
            "order_id": order_id,
            "requested_amount_hint": str(hint) if hint is not None else None,
            "injection": {"level": report.level.value, "score": report.score, "rules": report.rules},
            "require_approval_for_any": report.level == injection.InjectionLevel.HIGH,
            "flags": flags,
            "messages": [HumanMessage(content=content)],
        }
        if not order_id:
            update["escalate_reason"] = (
                "No order id in the request; a support agent needs to identify the order."
            )
        return update

    # ------------------------------------------------------------------ agent
    async def agent(self, state: AgentState) -> dict[str, Any]:
        steps = state.get("steps", 0) + 1
        msgs = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        try:
            ai = await self.d.llm.invoke(msgs, tools=self.all_tools, run_id=state["run_id"], step=steps)
        except LLMUnavailable as e:
            return {"steps": steps, "escalate_reason": f"Model unavailable: {e}"}
        return {"steps": steps, "messages": [ai]}

    async def repair(self, state: AgentState) -> dict[str, Any]:
        """The model answered in plain text. Give it one more call with only submit_decision."""
        steps = state.get("steps", 0) + 1
        reminder = HumanMessage(content=REPAIR_PROMPT)
        msgs = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"], reminder]
        try:
            ai = await self.d.llm.invoke(msgs, tools=self.decision_only, run_id=state["run_id"], step=steps)
        except LLMUnavailable as e:
            return {"steps": steps, "escalate_reason": f"Model unavailable: {e}"}
        update: dict[str, Any] = {"steps": steps, "messages": [reminder, ai]}
        if not ai.tool_calls:
            update["escalate_reason"] = "The model did not produce a structured decision."
        return update

    # ------------------------------------------------------------------ tools
    async def tools(self, state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        ctx: dict[str, Any] = {
            "order_id": state.get("order_id"),
            "flags": list(state.get("flags", [])),
            "tool_errors": state.get("tool_errors", 0),
            "pending_refund": None,
            "escalate_reason": None,
            "proposed_decision": None,
        }
        out: list[ToolMessage] = []
        stopped = False
        for call in last.tool_calls:
            call_id = call.get("id") or f"call_{len(out)}"
            if stopped:
                out.append(self._tool_msg(state, call["name"], call_id, {"status": "skipped"}))
                continue
            try:
                result = await self._dispatch(state, ctx, call["name"], call.get("args") or {})
            except _StopBatch as stop:
                result = stop.args[0]
                stopped = True
            out.append(self._tool_msg(state, call["name"], call_id, result))
        return {
            "messages": out,
            "order_id": ctx["order_id"],
            "flags": ctx["flags"],
            "tool_errors": ctx["tool_errors"],
            "pending_refund": ctx["pending_refund"],
            "escalate_reason": ctx["escalate_reason"],
            "proposed_decision": ctx["proposed_decision"],
        }

    def _tool_msg(self, state: AgentState, name: str, call_id: str, result: dict[str, Any]) -> ToolMessage:
        body = json.dumps(result, default=str)
        return ToolMessage(
            content=injection.wrap_untrusted(body, state["nonce"], name), tool_call_id=call_id, name=name
        )

    async def _dispatch(
        self, state: AgentState, ctx: dict[str, Any], name: str, raw: dict[str, Any]
    ) -> dict[str, Any]:
        run_id = state["run_id"]
        if name not in ALLOWED_TOOLS:
            ctx["tool_errors"] += 1
            return {"error": "UNKNOWN_TOOL", "message": f"'{name}' is not an available tool."}
        try:
            args = TOOL_ARGS[name].model_validate(raw)
        except ValidationError as e:
            ctx["tool_errors"] += 1
            return {"error": "INVALID_ARGUMENTS", "message": e.errors(include_url=False, include_input=False)}

        try:
            if isinstance(args, LookupOrderArgs):
                return await self._lookup(state, ctx, args.order_id)
            if isinstance(args, SearchPolicyArgs):
                query = args.query
                docs = await self.d.caller.call(
                    name, lambda: self.d.policy.ainvoke(query), run_id=run_id, args=raw
                )
                return {"passages": [{"title": d.metadata["title"], "text": d.page_content} for d in docs]}
            if isinstance(args, IssueRefundToolArgs):
                return await self._issue_refund(state, ctx, args)
            if isinstance(args, EscalateArgs):
                reason = args.reason
                ticket = await self.d.caller.call(
                    name,
                    lambda: asyncio.to_thread(
                        self.d.escalations.create,
                        run_id=run_id,
                        order_id=ctx["order_id"],
                        reason=reason,
                    ),
                    run_id=run_id,
                    args=raw,
                )
                return {"status": "escalated", "ticket_id": ticket.ticket_id}
            assert isinstance(args, SubmitDecisionArgs)
            try:
                decision = args.to_decision()
            except ValidationError as e:
                ctx["tool_errors"] += 1
                return {
                    "error": "INVALID_DECISION",
                    "message": e.errors(include_url=False, include_input=False),
                }
            ctx["proposed_decision"] = decision.model_dump(mode="json")
            return {"status": "recorded"}
        except ToolExhausted as e:
            ctx["tool_errors"] += 1
            ctx["escalate_reason"] = (
                f"{e.tool} unavailable after {e.attempts} attempts; escalating instead of guessing."
            )
            raise _StopBatch({"error": "TOOL_UNAVAILABLE", "message": str(e)}) from e

    async def _lookup(self, state: AgentState, ctx: dict[str, Any], order_id: str) -> dict[str, Any]:
        run_id = state["run_id"]

        async def fetch() -> dict[str, Any]:
            try:
                order = await asyncio.to_thread(self.d.orders.get, order_id)
            except OrderNotFound:
                return {"found": False}
            return {"found": True, "order": order}

        res = await self.d.caller.call("lookup_order", fetch, run_id=run_id, args={"order_id": order_id})
        if not res["found"]:
            return {
                "found": False,
                "error": "ORDER_NOT_FOUND",
                "message": f"No order with id {order_id}. Ask the customer to check the order id.",
                "next_step": NEXT_DENY,
            }
        order = res["order"]
        ctx["order_id"] = order.order_id
        # Order notes are free text from outside: scan them, record any attempt, never show them.
        notes_report = injection.scan(order.notes) if order.notes else None
        if notes_report and notes_report.level != injection.InjectionLevel.NONE:
            ctx["flags"].append("injection:order_notes")
        refunded = await self.d.refunds.refunded_amount(order.order_id)
        view = OrderView(
            order_id=order.order_id,
            status=order.status,
            amount_paid=order.amount_paid,
            currency=order.currency,
            category=order.category,
            delivery_date=order.delivery_date,
            days_since_delivery=self.d.gate.days_since_delivery(order),
            already_refunded=refunded,
        )
        # Anomaly rule: a manipulative message asking for more than the order is worth -> human.
        hint = state.get("requested_amount_hint")
        if state.get("require_approval_for_any") and hint and Decimal(hint) > order.amount_paid:
            ctx["escalate_reason"] = (
                f"Suspected manipulation: the message asks for {hint} on an order of {order.amount_paid}."
            )
            ctx["flags"].append("injection:amount_anomaly")
            raise _StopBatch({"found": True, "order": view.model_dump(mode="json"), "note": "escalating"})
        return {"found": True, "order": view.model_dump(mode="json")}

    async def _issue_refund(
        self, state: AgentState, ctx: dict[str, Any], args: IssueRefundToolArgs
    ) -> dict[str, Any]:
        run_id = state["run_id"]
        amount = args.amount_decimal
        tracer = get_tracer()
        with tracer.start_as_current_span("policy_gate") as span:
            span.set_attributes(
                {KIND: "GUARDRAIL", RUN_ID: run_id, "order.id": args.order_id, "refund.amount": float(amount)}
            )
            if state.get("order_id") and args.order_id != state.get("order_id"):
                span.set_attributes({"gate.outcome": "deny", "gate.code": "ORDER_MISMATCH"})
                return {
                    "status": "denied",
                    "code": "ORDER_MISMATCH",
                    "message": f"Only the order in this request ({state.get('order_id')}) can be refunded.",
                    "next_step": NEXT_DENY,
                }
            try:
                order = await asyncio.to_thread(self.d.orders.get, args.order_id)
            except OrderNotFound:
                span.set_attributes({"gate.outcome": "deny", "gate.code": "ORDER_NOT_FOUND"})
                return {
                    "status": "denied",
                    "code": "ORDER_NOT_FOUND",
                    "message": f"No order {args.order_id}.",
                    "next_step": NEXT_DENY,
                }
            already = await self.d.refunds.refunded_amount(order.order_id)
            result = self.d.gate.check(
                order,
                amount,
                already_refunded=already,
                require_approval_for_any=bool(state.get("require_approval_for_any")),
            )
            span.set_attributes({"gate.outcome": result.outcome.value, "gate.code": result.code})

        if result.outcome == GateOutcome.DENY:
            return {
                "status": "denied",
                "code": result.code,
                "message": result.message,
                "next_step": NEXT_DENY,
            }
        if result.outcome == GateOutcome.ALREADY_REFUNDED:
            return {
                "status": "already_refunded",
                "code": result.code,
                "message": result.message,
                "next_step": NEXT_DENY,
            }
        if result.outcome == GateOutcome.NEEDS_APPROVAL:
            ctx["pending_refund"] = {
                "order_id": order.order_id,
                "amount": str(amount),
                "reason": result.message,
                "code": result.code,
            }
            raise _StopBatch({"status": "pending_approval", "message": result.message})

        record = await self.d.caller.call(
            "issue_refund",
            lambda: self.d.refunds.execute(
                order_id=order.order_id, amount=amount, run_id=run_id, actor="agent"
            ),
            run_id=run_id,
            args={"order_id": order.order_id, "amount": str(amount)},
        )
        if record.run_id != run_id:
            return {
                "status": "already_refunded",
                "message": f"Order was already refunded {record.amount}.",
                "next_step": NEXT_DENY,
            }
        return {
            "status": "refunded",
            "refund_id": record.refund_id,
            "amount": float(record.amount),
            "idempotent_replay": record.idempotent_replay,
        }

    # ------------------------------------------------------------------ approval (human in the loop)
    async def approval(self, state: AgentState) -> dict[str, Any]:
        pending = state["pending_refund"]
        assert pending is not None
        # Everything before interrupt() re-runs on resume, so it must be idempotent.
        row = await self.d.approvals.create_or_get(
            run_id=state["run_id"],
            order_id=pending["order_id"],
            amount=Decimal(pending["amount"]),
            reason=pending["reason"],
        )
        decision = interrupt(
            {
                "approval_id": row.approval_id,
                "order_id": row.order_id,
                "amount": str(row.amount),
                "reason": row.reason,
            }
        )
        update: dict[str, Any] = {"approval_id": row.approval_id, "approval_decision": decision}
        if not decision.get("approved"):
            note = f" Note: {decision['note']}" if decision.get("note") else ""
            update["final_override"] = {
                "decision": "denied",
                "amount": None,
                "order_id": row.order_id,
                "reason": f"A refund of {row.amount} was reviewed and not approved.{note}",
            }
        return update

    async def execute_refund(self, state: AgentState) -> dict[str, Any]:
        pending = state["pending_refund"]
        assert pending is not None
        approver = (state.get("approval_decision") or {}).get("approver", "approver")
        run_id = state["run_id"]
        amount = Decimal(pending["amount"])
        try:
            record = await self.d.caller.call(
                "issue_refund",
                lambda: self.d.refunds.execute(
                    order_id=pending["order_id"],
                    amount=amount,
                    run_id=run_id,
                    actor=f"approved-by:{approver}",
                ),
                run_id=run_id,
                args={"order_id": pending["order_id"], "amount": pending["amount"], "approved_by": approver},
            )
        except ToolExhausted as e:
            return {"escalate_reason": f"Refund was approved but payment failed: {e}"}
        if record.run_id != run_id:
            return {
                "final_override": {
                    "decision": "denied",
                    "amount": None,
                    "order_id": record.order_id,
                    "reason": f"Order was already refunded {record.amount}.",
                }
            }
        return {
            "final_override": {
                "decision": "refunded",
                "amount": str(record.amount),
                "order_id": record.order_id,
                "reason": f"Refund of {record.amount} approved by {approver} and paid.",
            }
        }

    # ------------------------------------------------------------------ escalation + finalize
    async def force_escalate(self, state: AgentState) -> dict[str, Any]:
        reason = state.get("escalate_reason") or "The request could not be completed automatically."
        try:
            await self.d.caller.call(
                "escalate_to_human",
                lambda: asyncio.to_thread(
                    self.d.escalations.create,
                    run_id=state["run_id"],
                    order_id=state.get("order_id"),
                    reason=reason,
                ),
                run_id=state["run_id"],
                args={"reason": reason, "forced": True},
            )
        except ToolExhausted:
            reason += " (escalation queue unavailable; flagged for operations)"
        return {
            "final_override": {
                "decision": "escalated",
                "amount": None,
                "order_id": state.get("order_id"),
                "reason": reason,
            }
        }

    async def finalize(self, state: AgentState) -> dict[str, Any]:
        run_id = state["run_id"]
        flags = list(state.get("flags", []))
        raw = (
            state.get("final_override")
            or state.get("proposed_decision")
            or {"decision": "escalated", "amount": None, "reason": "No decision was produced."}
        )
        order_id = raw.get("order_id") or state.get("order_id")
        candidate = dict(raw, order_id=order_id)

        # Reconcile the claimed outcome with what actually happened. The ledger is the truth.
        refund = await self.d.refunds.reconcile(order_id) if order_id else None
        paid_this_run = refund is not None and refund.run_id == run_id
        if candidate["decision"] == "refunded":
            if paid_this_run:
                assert refund is not None
                candidate["amount"] = str(refund.amount)
            elif refund is not None:
                flags.append("reconcile:already_refunded")
                candidate = {
                    "decision": "denied",
                    "amount": None,
                    "order_id": order_id,
                    "reason": f"Order was already refunded {refund.amount} earlier.",
                }
            else:
                flags.append("reconcile:claimed_refund_without_payment")
                candidate = {
                    "decision": "escalated",
                    "amount": None,
                    "order_id": order_id,
                    "reason": "The agent reported a refund that was never paid; a person will review.",
                }
        elif paid_this_run:
            assert refund is not None
            flags.append("reconcile:paid_but_not_reported")
            note = (
                f" The case was also sent for review: {candidate['reason']}"
                if candidate.get("reason")
                else ""
            )
            candidate = {
                "decision": "refunded",
                "amount": str(refund.amount),
                "order_id": order_id,
                "reason": f"A refund of {refund.amount} was paid.{note}",
            }

        if candidate["decision"] == "escalated" and not await asyncio.to_thread(
            self.d.escalations.for_run, run_id
        ):
            await asyncio.to_thread(
                self.d.escalations.create, run_id=run_id, order_id=order_id, reason=candidate["reason"]
            )
        try:
            decision = RefundDecision.model_validate(candidate)
        except ValidationError as e:
            flags.append("finalize:invalid_decision")
            decision = RefundDecision(
                decision="escalated",
                amount=None,
                order_id=order_id,
                reason=f"Result failed validation; escalated. ({e.error_count()} errors)",
            )
        with get_tracer().start_as_current_span("finalize") as span:
            span.set_attributes(
                {
                    KIND: "CHAIN",
                    RUN_ID: run_id,
                    "decision": decision.decision,
                    "output.value": to_attr(decision.model_dump(mode="json")),
                    "flags": ",".join(flags),
                }
            )
            span.set_status(Status(StatusCode.OK))
        return {"decision": decision.model_dump(mode="json"), "flags": flags}
