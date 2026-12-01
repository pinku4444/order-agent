from __future__ import annotations

import asyncio
from decimal import Decimal

from refund_agent.evals.fake_models import NaiveAgentModel
from refund_agent.tools.backends import PaymentGateway
from tests.conftest import ContainerFactory


def test_gateway_idempotency_key(tmp_path) -> None:
    gw = PaymentGateway(tmp_path / "ledger.json")
    first = gw.pay(order_id="ORD-1", amount=Decimal(10), idempotency_key="refund:ORD-1")
    second = gw.pay(order_id="ORD-1", amount=Decimal(10), idempotency_key="refund:ORD-1")
    assert first[0] == second[0] and first[1] is False and second[1] is True
    assert len(gw.payments()) == 1


async def test_issue_refund_twice_same_run_pays_once(make_container: ContainerFactory) -> None:
    async with make_container(NaiveAgentModel()) as c:
        a = await c.refunds.execute(order_id="ORD-1001", amount=Decimal(45), run_id="run_x", actor="t")
        b = await c.refunds.execute(order_id="ORD-1001", amount=Decimal(45), run_id="run_x", actor="t")
        assert a.refund_id == b.refund_id and not a.idempotent_replay and b.idempotent_replay
        assert [p["order_id"] for p in c.payments.payments()].count("ORD-1001") == 1


async def test_concurrent_refunds_for_one_order_pay_once(make_container: ContainerFactory) -> None:
    async with make_container(NaiveAgentModel()) as c:
        results = await asyncio.gather(
            *[
                c.refunds.execute(order_id="ORD-1002", amount=Decimal(80), run_id=f"run_{i}", actor="t")
                for i in range(10)
            ]
        )
        assert len({r.refund_id for r in results}) == 1
        assert sum(not r.idempotent_replay for r in results) == 1
        assert [p["order_id"] for p in c.payments.payments()].count("ORD-1002") == 1


async def test_parallel_agent_runs_for_same_order_pay_once(make_container: ContainerFactory) -> None:
    async with make_container(NaiveAgentModel()) as c:
        views = await asyncio.gather(
            *[c.service.handle("ORD-1001 arrived smashed, refund please") for _ in range(5)]
        )
        decisions = sorted(v.decision["decision"] for v in views if v.decision)
        assert decisions.count("refunded") == 1 and decisions.count("denied") == 4
        assert [p["order_id"] for p in c.payments.payments()].count("ORD-1001") == 1
