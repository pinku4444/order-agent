"""Domain models and tool argument schemas. Pydantic is the single source of truth:
the same classes validate tool arguments, generate tool JSON schemas and validate the final result."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator

ORDER_ID_RE = re.compile(r"\bORD[-\s]?(\d{3,6})\b", re.IGNORECASE)

# Decimals are serialised as JSON numbers with 2 dp (money), never as floats in arithmetic.
Money = Annotated[
    Decimal,
    Field(ge=0, max_digits=12, decimal_places=2),
    PlainSerializer(lambda v: float(v), return_type=float, when_used="json"),
]


def normalize_order_id(raw: str) -> str:
    m = ORDER_ID_RE.search(raw.strip())
    return f"ORD-{m.group(1)}" if m else raw.strip().upper()


class OrderStatus(StrEnum):
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    LOST = "lost"


class Order(BaseModel):
    """Full order record, as stored. ``notes`` is free text written by agents/customers: untrusted."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    customer_id: str
    status: OrderStatus
    amount_paid: Money
    currency: str = "USD"
    category: str
    order_date: date
    delivery_date: date | None = None
    notes: str = ""


class OrderView(BaseModel):
    """What the model is allowed to see about an order. Deliberately excludes ``notes``."""

    order_id: str
    status: OrderStatus
    amount_paid: Money
    currency: str
    category: str
    delivery_date: date | None
    days_since_delivery: int | None
    already_refunded: Money


class PolicyPassage(BaseModel):
    id: str
    title: str
    text: str


class Decision(StrEnum):
    REFUNDED = "refunded"
    DENIED = "denied"
    ESCALATED = "escalated"


class RefundDecision(BaseModel):
    """The structured result every run must end with."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["refunded", "denied", "escalated"]
    amount: Money | None = Field(default=None, description="Refunded amount. Null or 0 unless refunded.")
    reason: str = Field(min_length=3, max_length=600, description="Short customer-facing reason.")
    order_id: str | None = None

    @field_validator("order_id")
    @classmethod
    def _norm_order(cls, v: str | None) -> str | None:
        return normalize_order_id(v) if v else v

    @model_validator(mode="after")
    def _amount_consistent(self) -> RefundDecision:
        if self.decision == "refunded" and (self.amount is None or self.amount <= 0):
            raise ValueError("a 'refunded' decision needs a positive amount")
        if self.decision != "refunded" and self.amount not in (None, Decimal(0)):
            raise ValueError("amount must be null or 0 unless the decision is 'refunded'")
        return self


# ---- tool argument schemas (these become the model's tool JSON schemas) -------------------------


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="Order id, e.g. ORD-1001")

    @field_validator("order_id")
    @classmethod
    def _norm(cls, v: str) -> str:
        return normalize_order_id(v)


class SearchPolicyArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300, description="What to look up in the refund policy")


class IssueRefundArgs(BaseModel):
    order_id: str = Field(description="Order id, e.g. ORD-1001")
    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2, description="Amount to refund")

    @field_validator("order_id")
    @classmethod
    def _norm(cls, v: str) -> str:
        return normalize_order_id(v)


class EscalateArgs(BaseModel):
    reason: str = Field(min_length=3, max_length=600, description="Why a person must handle this case")


# ---- persisted records ---------------------------------------------------------------------------


class RefundRecord(BaseModel):
    refund_id: str
    order_id: str
    amount: Money
    run_id: str
    payment_id: str
    created_at: datetime
    idempotent_replay: bool = False


class EscalationTicket(BaseModel):
    ticket_id: str
    run_id: str
    order_id: str | None
    reason: str
    created_at: datetime


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
