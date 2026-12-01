from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from refund_agent.domain.models import RunStatus
from refund_agent.infra.db import Database, RunRow


class RunNotFound(Exception):
    pass


class RunRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def create(self, message: str, idempotency_key: str | None = None) -> tuple[RunRow, bool]:
        """Create a queued run. With an idempotency key, a repeat request returns the original run
        (``created=False``) instead of starting a second one."""
        if idempotency_key:
            existing = await self.by_idempotency_key(idempotency_key)
            if existing:
                return existing, False
        row = RunRow(
            run_id=f"run_{uuid.uuid4().hex[:16]}",
            status=RunStatus.QUEUED.value,
            message=message,
            idempotency_key=idempotency_key,
        )
        try:
            async with self.db.session() as s:
                s.add(row)
        except IntegrityError:  # lost a race with an identical request
            assert idempotency_key
            existing = await self.by_idempotency_key(idempotency_key)
            assert existing is not None
            return existing, False
        return row, True

    async def by_idempotency_key(self, key: str) -> RunRow | None:
        async with self.db.session() as s:
            return await s.scalar(select(RunRow).where(RunRow.idempotency_key == key))

    async def get(self, run_id: str) -> RunRow:
        async with self.db.session() as s:
            row = await s.get(RunRow, run_id)
            if row is None:
                raise RunNotFound(run_id)
            return row

    async def update(self, run_id: str, **values: Any) -> None:
        async with self.db.session() as s:
            row = await s.get(RunRow, run_id)
            if row is None:
                raise RunNotFound(run_id)
            for k, v in values.items():
                setattr(row, k, v)

    async def count_by_status(self, *statuses: RunStatus) -> int:
        async with self.db.session() as s:
            q = select(func.count()).select_from(RunRow).where(RunRow.status.in_([x.value for x in statuses]))
            return int(await s.scalar(q) or 0)
