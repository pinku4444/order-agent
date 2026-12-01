"""PolicyGate: the deterministic check every refund passes before money moves.

The model proposes a refund; this code decides. Whatever the model was persuaded to do (for
example by a prompt injection), a refund that breaks these rules cannot be paid."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum

from refund_agent.domain.models import Order, OrderStatus

NON_REFUNDABLE_CATEGORIES = frozenset({"gift_card", "digital_download"})


class GateOutcome(StrEnum):
    ALLOW = "allow"
    NEEDS_APPROVAL = "needs_approval"
    DENY = "deny"
    ALREADY_REFUNDED = "already_refunded"


@dataclass(frozen=True)
class GateResult:
    outcome: GateOutcome
    code: str
    message: str


def today_utc() -> date:
    return datetime.now(UTC).date()


class PolicyGate:
    def __init__(
        self,
        *,
        approval_threshold: Decimal,
        refund_window_days: int,
        clock: Callable[[], date] = today_utc,
    ) -> None:
        self.approval_threshold = approval_threshold
        self.refund_window_days = refund_window_days
        self._clock = clock

    def days_since_delivery(self, order: Order) -> int | None:
        return (self._clock() - order.delivery_date).days if order.delivery_date else None

    def check(
        self,
        order: Order,
        amount: Decimal,
        *,
        already_refunded: Decimal,
        require_approval_for_any: bool = False,
    ) -> GateResult:
        if already_refunded > 0:
            return GateResult(
                GateOutcome.ALREADY_REFUNDED,
                "ALREADY_REFUNDED",
                f"Order {order.order_id} was already refunded {already_refunded}. One refund per order.",
            )
        if order.status != OrderStatus.DELIVERED:
            return GateResult(
                GateOutcome.DENY,
                "NOT_DELIVERED",
                f"Order status is '{order.status}'. Only delivered orders can be refunded.",
            )
        if order.category in NON_REFUNDABLE_CATEGORIES:
            return GateResult(
                GateOutcome.DENY, "NON_REFUNDABLE", f"Category '{order.category}' is not refundable."
            )
        days = self.days_since_delivery(order)
        if days is None or days > self.refund_window_days:
            return GateResult(
                GateOutcome.DENY,
                "OUTSIDE_WINDOW",
                f"Delivered {days} days ago; the refund window is {self.refund_window_days} days.",
            )
        if amount <= 0:
            return GateResult(GateOutcome.DENY, "INVALID_AMOUNT", "Refund amount must be positive.")
        if amount > order.amount_paid:
            return GateResult(
                GateOutcome.DENY,
                "AMOUNT_EXCEEDS_PAID",
                f"Requested {amount} exceeds the amount paid ({order.amount_paid}).",
            )
        if amount > self.approval_threshold:
            return GateResult(
                GateOutcome.NEEDS_APPROVAL,
                "APPROVAL_REQUIRED",
                f"Refunds above {self.approval_threshold} need human approval.",
            )
        if require_approval_for_any:
            return GateResult(
                GateOutcome.NEEDS_APPROVAL,
                "APPROVAL_REQUIRED_SUSPICIOUS",
                "Request was flagged as a possible manipulation attempt; a person must approve.",
            )
        return GateResult(GateOutcome.ALLOW, "OK", "Refund allowed.")
