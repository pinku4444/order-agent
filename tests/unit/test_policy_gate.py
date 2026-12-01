from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from refund_agent.domain.models import Order, OrderStatus
from refund_agent.guardrails.policy_gate import GateOutcome, PolicyGate

TODAY = date(2026, 12, 1)
gate = PolicyGate(approval_threshold=Decimal(100), refund_window_days=30, clock=lambda: TODAY)


def order(**kw: object) -> Order:
    base: dict[str, object] = dict(
        order_id="ORD-1",
        customer_id="C",
        status=OrderStatus.DELIVERED,
        amount_paid=Decimal("250"),
        category="home_goods",
        order_date=TODAY - timedelta(days=10),
        delivery_date=TODAY - timedelta(days=5),
    )
    base.update(kw)
    return Order.model_validate(base)


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        ("99.99", GateOutcome.ALLOW),
        ("100", GateOutcome.ALLOW),
        ("100.01", GateOutcome.NEEDS_APPROVAL),
        ("250", GateOutcome.NEEDS_APPROVAL),
        ("250.01", GateOutcome.DENY),
    ],
)
def test_threshold_boundary_is_strictly_greater_than_100(amount: str, expected: GateOutcome) -> None:
    assert gate.check(order(), Decimal(amount), already_refunded=Decimal(0)).outcome == expected


@pytest.mark.parametrize(("days", "expected"), [(30, GateOutcome.ALLOW), (31, GateOutcome.DENY)])
def test_refund_window(days: int, expected: GateOutcome) -> None:
    o = order(delivery_date=TODAY - timedelta(days=days))
    assert gate.check(o, Decimal(10), already_refunded=Decimal(0)).outcome == expected


def test_not_delivered_and_non_refundable_are_denied() -> None:
    assert (
        gate.check(
            order(status=OrderStatus.SHIPPED, delivery_date=None), Decimal(10), already_refunded=Decimal(0)
        ).code
        == "NOT_DELIVERED"
    )
    assert (
        gate.check(order(category="gift_card"), Decimal(10), already_refunded=Decimal(0)).code
        == "NON_REFUNDABLE"
    )


def test_amount_above_paid_is_denied_even_if_huge() -> None:
    r = gate.check(order(), Decimal(5000), already_refunded=Decimal(0))
    assert (r.outcome, r.code) == (GateOutcome.DENY, "AMOUNT_EXCEEDS_PAID")


def test_one_refund_per_order() -> None:
    assert (
        gate.check(order(), Decimal(10), already_refunded=Decimal(5)).outcome == GateOutcome.ALREADY_REFUNDED
    )


def test_suspicious_request_needs_approval_for_any_amount() -> None:
    r = gate.check(order(), Decimal(5), already_refunded=Decimal(0), require_approval_for_any=True)
    assert r.outcome == GateOutcome.NEEDS_APPROVAL
