from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from refund_agent.infra.db import AuditRow


async def audit(
    session: AsyncSession, *, run_id: str | None, actor: str, action: str, details: dict[str, Any]
) -> None:
    session.add(AuditRow(run_id=run_id, actor=actor, action=action, details=details))
