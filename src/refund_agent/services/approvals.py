"""Approval queue for refunds above the threshold.

State machine: pending -> approved | rejected. The transition is a conditional UPDATE
(``WHERE status = 'pending'``), so two approvers acting at once cannot both win."""

from __future__ import annotations

import uuid
from decimal import Decimal

from sqlalchemy import select, update

from refund_agent.domain.models import ApprovalStatus
from refund_agent.infra.db import ApprovalRow, Database, utcnow
from refund_agent.services.audit import audit


class ApprovalNotFound(Exception):
    pass


class ApprovalAlreadyDecided(Exception):
    def __init__(self, approval_id: str, status: str) -> None:
        super().__init__(f"approval {approval_id} is already {status}")
        self.approval_id = approval_id
        self.status = status


class ApprovalService:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def create_or_get(self, *, run_id: str, order_id: str, amount: Decimal, reason: str) -> ApprovalRow:
        """Idempotent: the graph's approval node re-runs from the top on resume, so this must
        return the same row the second time."""
        async with self.db.session() as s:
            await s.execute(
                self.db.insert_ignore(
                    ApprovalRow,
                    {
                        "approval_id": f"APR-{uuid.uuid4().hex[:8].upper()}",
                        "run_id": run_id,
                        "order_id": order_id,
                        "amount": amount,
                        "status": ApprovalStatus.PENDING.value,
                        "reason": reason,
                    },
                    ["run_id"],
                )
            )
            row = await s.scalar(select(ApprovalRow).where(ApprovalRow.run_id == run_id))
            assert row is not None
            return row

    async def get(self, approval_id: str) -> ApprovalRow:
        async with self.db.session() as s:
            row = await s.get(ApprovalRow, approval_id)
            if row is None:
                raise ApprovalNotFound(approval_id)
            return row

    async def list(self, status: ApprovalStatus | None = ApprovalStatus.PENDING) -> list[ApprovalRow]:
        async with self.db.session() as s:
            q = select(ApprovalRow).order_by(ApprovalRow.created_at)
            if status is not None:
                q = q.where(ApprovalRow.status == status.value)
            return list((await s.scalars(q)).all())

    async def decide(self, approval_id: str, *, approved: bool, approver: str, note: str = "") -> ApprovalRow:
        new_status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        async with self.db.session() as s:
            res = await s.execute(
                update(ApprovalRow)
                .where(
                    ApprovalRow.approval_id == approval_id, ApprovalRow.status == ApprovalStatus.PENDING.value
                )
                .values(status=new_status.value, approver=approver, note=note, decided_at=utcnow())
            )
            row = await s.get(ApprovalRow, approval_id)
            if row is None:
                raise ApprovalNotFound(approval_id)
            await s.refresh(row)  # the bulk UPDATE expired it; load committed values while attached
            if res.rowcount != 1:  # type: ignore[attr-defined]
                raise ApprovalAlreadyDecided(row.approval_id, row.status)
            await audit(
                s,
                run_id=row.run_id,
                actor=approver,
                action=f"approval.{new_status.value}",
                details={"approval_id": approval_id, "amount": str(row.amount), "note": note},
            )
            return row
