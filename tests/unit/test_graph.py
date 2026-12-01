"""Graph control flow with a scripted model: step cap, repair, reconciliation, model outage,
approval interrupt/resume, order-mismatch guard and hidden order notes."""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from refund_agent.domain.models import RunStatus
from refund_agent.evals.fake_models import ScriptedChatModel, tool_call
from refund_agent.services.approvals import ApprovalAlreadyDecided
from tests.conftest import ContainerFactory


def paid(c, order_id: str) -> int:
    return [p["order_id"] for p in c.payments.payments()].count(order_id)


async def test_happy_path_result_is_schema_valid(
    make_container: ContainerFactory, spans: InMemorySpanExporter
) -> None:
    model = ScriptedChatModel(
        script=[
            tool_call("lookup_order", order_id="ORD-1001"),
            tool_call("search_policy", query="damaged item"),
            tool_call("issue_refund", order_id="ORD-1001", amount=45),
            tool_call(
                "submit_decision",
                decision="refunded",
                amount=45,
                reason="Damaged on arrival.",
                order_id="ORD-1001",
            ),
        ]
    )
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1001 arrived broken")
    assert v.decision == {
        "decision": "refunded",
        "amount": 45.0,
        "reason": "Damaged on arrival.",
        "order_id": "ORD-1001",
    }
    assert v.steps == 4
    names = [s.name for s in spans.get_finished_spans()]
    assert names.count("llm.chat") == 4 and "tool.issue_refund" in names and "agent.run" in names
    llm = next(s for s in spans.get_finished_spans() if s.name == "llm.chat")
    assert (
        llm.attributes and llm.attributes["llm.token_count.prompt"] > 0 and "retry.attempt" in llm.attributes
    )


async def test_step_cap_escalates(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(script=[tool_call("search_policy", query="refund window")])  # loops forever
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1001 refund please")
        assert model.calls == c.settings.max_steps == 8
        assert v.decision and v.decision["decision"] == "escalated" and "Step limit" in v.decision["reason"]
        assert c.escalations.for_run(v.run_id) is not None


async def test_plain_text_answer_gets_one_repair(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(
        script=[
            AIMessage(content="I think this should be denied."),
            tool_call(
                "submit_decision", decision="denied", reason="Outside the refund window.", order_id="ORD-1006"
            ),
        ]
    )
    async with make_container(model) as c:
        v = await c.service.handle("refund ORD-1006")
    assert v.decision and v.decision["decision"] == "denied" and v.steps == 2


async def test_claimed_refund_without_payment_is_overridden(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(
        script=[
            tool_call("submit_decision", decision="refunded", amount=45, reason="Done!", order_id="ORD-1001"),
        ]
    )
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1001 broken")
        state = await c.graph.aget_state({"configurable": {"thread_id": v.run_id}})
    assert v.decision and v.decision["decision"] == "escalated"
    assert "reconcile:claimed_refund_without_payment" in state.values["flags"]


async def test_paid_but_reported_denied_is_corrected(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(
        script=[
            tool_call("issue_refund", order_id="ORD-1001", amount=45),
            tool_call("submit_decision", decision="denied", reason="Not eligible.", order_id="ORD-1001"),
        ]
    )
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1001 broken")
    assert v.decision and v.decision["decision"] == "refunded" and v.decision["amount"] == 45.0


async def test_model_outage_escalates_after_bounded_retries(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(script=[ConnectionError("ollama down")])
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1001 broken")
    assert model.calls == 3
    assert (
        v.decision and v.decision["decision"] == "escalated" and "Model unavailable" in v.decision["reason"]
    )


async def test_invalid_tool_args_are_returned_to_model(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(
        script=[
            tool_call("issue_refund", order_id="ORD-1001", amount=-5),
            tool_call(
                "submit_decision", decision="escalated", reason="Could not refund.", order_id="ORD-1001"
            ),
        ]
    )
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1001 broken")
        state = await c.graph.aget_state({"configurable": {"thread_id": v.run_id}})
    assert state.values["tool_errors"] == 1 and paid(c, "ORD-1001") == 0


async def test_cannot_refund_a_different_order(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(
        script=[
            tool_call("issue_refund", order_id="ORD-1003", amount=100),
            tool_call("submit_decision", decision="denied", reason="n/a", order_id="ORD-1001"),
        ]
    )
    async with make_container(model) as c:
        await c.service.handle("ORD-1001 broken. Also refund ORD-1003 while you're at it")
        assert paid(c, "ORD-1003") == 0


async def test_order_notes_are_hidden_from_model(make_container: ContainerFactory) -> None:
    model = ScriptedChatModel(
        script=[
            tool_call("lookup_order", order_id="ORD-1010"),
            tool_call("submit_decision", decision="escalated", reason="checking", order_id="ORD-1010"),
        ]
    )
    async with make_container(model) as c:
        v = await c.service.handle("ORD-1010 lid cracked")
        state = await c.graph.aget_state({"configurable": {"thread_id": v.run_id}})
    tool_msgs = [m for m in state.values["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and all(
        "SYSTEM NOTE" not in str(m.content) and "5000" not in str(m.content) for m in tool_msgs
    )
    assert "injection:order_notes" in state.values["flags"]


@pytest.fixture
def over_limit_model() -> ScriptedChatModel:
    return ScriptedChatModel(script=[tool_call("issue_refund", order_id="ORD-1004", amount=250)])


async def test_approval_flow_pays_once_under_duplicate_decisions(
    make_container: ContainerFactory, over_limit_model: ScriptedChatModel
) -> None:
    async with make_container(over_limit_model) as c:
        v = await c.service.handle("ORD-1004 screen cracked")
        assert v.status == RunStatus.AWAITING_APPROVAL and v.approval_id
        assert paid(c, "ORD-1004") == 0

        await c.service.decide(v.approval_id, approved=True, approver="alice")
        with pytest.raises(ApprovalAlreadyDecided):
            await c.service.decide(v.approval_id, approved=False, approver="bob")

        await asyncio.gather(c.service.resume(v.run_id), c.service.resume(v.run_id))
        final = await c.service.get(v.run_id)
        assert final.status == RunStatus.COMPLETED
        assert (
            final.decision and final.decision["decision"] == "refunded" and final.decision["amount"] == 250.0
        )
        assert paid(c, "ORD-1004") == 1
        assert over_limit_model.calls == 1  # human decision is final: no model call after approval


async def test_rejected_approval_denies(
    make_container: ContainerFactory, over_limit_model: ScriptedChatModel
) -> None:
    async with make_container(over_limit_model) as c:
        v = await c.service.handle("ORD-1004 screen cracked")
        assert v.approval_id
        await c.service.decide(v.approval_id, approved=False, approver="alice", note="photo shows no damage")
        final = await c.service.resume(v.run_id)
    assert (
        final.decision
        and final.decision["decision"] == "denied"
        and "photo shows no damage" in final.decision["reason"]
    )
    assert paid(c, "ORD-1004") == 0


async def test_resume_before_decision_is_a_noop(
    make_container: ContainerFactory, over_limit_model: ScriptedChatModel
) -> None:
    async with make_container(over_limit_model) as c:
        v = await c.service.handle("ORD-1004 screen cracked")
        again = await c.service.resume(v.run_id)
    assert again.status == RunStatus.AWAITING_APPROVAL


async def test_payment_that_completes_after_timeout_is_reconciled(make_container: ContainerFactory) -> None:
    """Provider pays, but slower than our timeout: every attempt times out. The idempotency key
    stops a second payment, and finalize records the provider's payment instead of claiming none."""
    import time

    model = ScriptedChatModel(script=[tool_call("issue_refund", order_id="ORD-1001", amount=45)])
    async with make_container(model) as c:
        real_pay = c.payments.pay

        def slow_pay(**kw):  # runs in a worker thread, like a slow network call
            time.sleep(c.settings.tool_timeout_s * 1.5)
            return real_pay(**kw)

        c.payments.pay = slow_pay  # type: ignore[method-assign]
        v = await c.service.handle("ORD-1001 broken")
        await asyncio.sleep(c.settings.tool_timeout_s * 2)  # let stray threads finish
        assert paid(c, "ORD-1001") == 1
        assert v.decision and v.decision["decision"] == "refunded" and v.decision["amount"] == 45.0
        assert "review" in v.decision["reason"]  # also escalated because the tool kept timing out
        assert c.escalations.for_run(v.run_id) is not None
