"""Tool definitions given to the model (native tool calling). Arguments are Pydantic models; the
JSON schemas sent to the model are generated from them and simplified for a small model."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from refund_agent.domain.models import (
    EscalateArgs,
    LookupOrderArgs,
    RefundDecision,
    SearchPolicyArgs,
    normalize_order_id,
)


class IssueRefundToolArgs(BaseModel):
    order_id: str = Field(description="Order id, e.g. ORD-1001")
    amount: float = Field(gt=0, le=1_000_000, description="Amount to refund, at most the order's amount_paid")

    @field_validator("order_id")
    @classmethod
    def _norm(cls, v: str) -> str:
        return normalize_order_id(v)

    @property
    def amount_decimal(self) -> Decimal:
        return Decimal(str(self.amount)).quantize(Decimal("0.01"))


class SubmitDecisionArgs(BaseModel):
    decision: Literal["refunded", "denied", "escalated"]
    amount: float | None = Field(
        default=None, description="Refunded amount; null unless decision is refunded"
    )
    reason: str = Field(description="Short reason for the customer")
    order_id: str | None = Field(default=None, description="Order id, e.g. ORD-1001")

    def to_decision(self) -> RefundDecision:
        amount = Decimal(str(self.amount)).quantize(Decimal("0.01")) if self.amount is not None else None
        if self.decision != "refunded" and amount == 0:
            amount = None
        return RefundDecision(
            decision=self.decision, amount=amount, reason=self.reason, order_id=self.order_id
        )


TOOL_ARGS: dict[str, type[BaseModel]] = {
    "lookup_order": LookupOrderArgs,
    "search_policy": SearchPolicyArgs,
    "issue_refund": IssueRefundToolArgs,
    "escalate_to_human": EscalateArgs,
    "submit_decision": SubmitDecisionArgs,
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "lookup_order": (
        "Get an order's status, amount_paid, delivery_date, days_since_delivery and already_refunded."
    ),
    "search_policy": "Search the refund policy. Returns the most relevant policy passages.",
    "issue_refund": "Refund the customer. Large refunds are sent for human approval automatically.",
    "escalate_to_human": "Hand the case to a human support agent, with the reason.",
    "submit_decision": "Final step. Record the outcome: refunded, denied or escalated.",
}

ALLOWED_TOOLS = frozenset(TOOL_ARGS)


def _simplify(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop titles and flatten Optional[x] so a 4B model sees a short, plain schema."""
    props: dict[str, Any] = {}
    for name, p in schema.get("properties", {}).items():
        p = {k: v for k, v in p.items() if k not in ("title", "default")}
        if "anyOf" in p:
            types = [t.get("type") for t in p.pop("anyOf") if t.get("type") != "null"]
            p["type"] = types[0] if types else "string"
        props[name] = p
    return {"type": "object", "properties": props, "required": schema.get("required", [])}


def tool_schemas(names: list[str] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "parameters": _simplify(TOOL_ARGS[name].model_json_schema()),
            },
        }
        for name in (names or list(TOOL_ARGS))
    ]
