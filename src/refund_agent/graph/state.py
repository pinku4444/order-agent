from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # conversation
    messages: Annotated[list[BaseMessage], add_messages]
    customer_message: str
    # run identity / spotlighting
    run_id: str
    nonce: str
    steps: int  # number of model calls so far (hard cap: settings.max_steps)
    # hints extracted deterministically by guard_input (never used for payment)
    order_id: str | None
    requested_amount_hint: str | None
    injection: dict[str, Any]
    require_approval_for_any: bool
    flags: list[str]
    tool_errors: int
    # control flow
    pending_refund: dict[str, Any] | None
    approval_id: str | None
    approval_decision: dict[str, Any] | None
    escalate_reason: str | None
    proposed_decision: dict[str, Any] | None
    final_override: dict[str, Any] | None
    # result
    decision: dict[str, Any] | None
