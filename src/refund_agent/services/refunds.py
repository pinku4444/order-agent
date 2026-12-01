"""Idempotent refund execution.

Two layers make a double payment impossible:
1. Our ``refunds`` table has a UNIQUE ``order_id``; we check it under a per-order lock first.
2. The payment provider receives the idempotency key ``refund:{order_id}``; a repeated key returns
   the original payment. This covers the gap where the provider paid but our insert never happened.
"""

from __future__ import annotations

import asyncio
import uuid
from decimal import Decimal

from sqlalchemy import select

from refund_agent.domain.models import RefundRecord
from refund_agent.infra.db import Database, RefundRow
from refund_agent.services.audit import audit
from refund_agent.tools.backends import PaymentGateway


def idempotency_key(order_id: str) -> str:
    return f"refund:{order_id}"


def _record(row: RefundRow, replay: bool) -> RefundRecord:
    return RefundRecord(
        refund_id=row.refund_id,
        order_id=row.order_id,
        amount=row.amount,
        run_id=row.run_id,
        payment_id=row.payment_id,
        created_at=row.created_at,
        idempotent_replay=replay,
    )


class RefundService:
    def __init__(self, db: Database, gateway: PaymentGateway) -> None:
        self.db = db
        self.gateway = gateway

    async def for_order(self, order_id: str) -> RefundRecord | None:
        async with self.db.session() as s:
            row = await s.scalar(select(RefundRow).where(RefundRow.order_id == order_id))
            return _record(row, replay=True) if row else None

    async def refunded_amount(self, order_id: str) -> Decimal:
        rec = await self.for_order(order_id)
        return rec.amount if rec else Decimal(0)

    async def execute(self, *, order_id: str, amount: Decimal, run_id: str, actor: str) -> RefundRecord:
        async with self.db.session() as s, self.db.order_lock(s, order_id):
            existing = await s.scalar(select(RefundRow).where(RefundRow.order_id == order_id))
            if existing is not None:
                return _record(existing, replay=True)

            payment_id, provider_replay = await asyncio.to_thread(
                self.gateway.pay,
                order_id=order_id,
                amount=amount,
                idempotency_key=idempotency_key(order_id),
                metadata={"run_id": run_id},
            )
            await s.execute(
                self.db.insert_ignore(
                    RefundRow,
                    {
                        "refund_id": f"rf_{uuid.uuid4().hex[:12]}",
                        "order_id": order_id,
                        "amount": amount,
                        "run_id": run_id,
                        "payment_id": payment_id,
                    },
                    ["order_id"],
                )
            )
            row = await s.scalar(select(RefundRow).where(RefundRow.order_id == order_id))
            assert row is not None
            created_now = row.run_id == run_id and row.payment_id == payment_id and not provider_replay
            await audit(
                s,
                run_id=run_id,
                actor=actor,
                action="refund.paid" if created_now else "refund.replayed",
                details={"order_id": order_id, "amount": str(row.amount), "payment_id": row.payment_id},
            )
            return _record(row, replay=not created_now)

    async def reconcile(self, order_id: str) -> RefundRecord | None:
        """The payment provider is the source of truth. If it holds a payment our DB never
        recorded (e.g. a call timed out after the provider had already paid), record it now."""
        rec = await self.for_order(order_id)
        if rec is not None:
            return rec
        payment = await asyncio.to_thread(self.gateway.find, idempotency_key(order_id))
        if payment is None:
            return None
        run_id = (payment.get("metadata") or {}).get("run_id", "unknown")
        async with self.db.session() as s, self.db.order_lock(s, order_id):
            await s.execute(
                self.db.insert_ignore(
                    RefundRow,
                    {
                        "refund_id": f"rf_{uuid.uuid4().hex[:12]}",
                        "order_id": order_id,
                        "amount": Decimal(payment["amount"]),
                        "run_id": run_id,
                        "payment_id": payment["payment_id"],
                    },
                    ["order_id"],
                )
            )
            await audit(
                s,
                run_id=run_id,
                actor="reconciler",
                action="refund.recorded_from_provider",
                details={"order_id": order_id, "payment_id": payment["payment_id"]},
            )
        return await self.for_order(order_id)
