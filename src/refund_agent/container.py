"""Composition root: builds every dependency from Settings. Tests pass overrides (fake model,
fixed clock, in-memory checkpointer)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from refund_agent.config import Settings
from refund_agent.graph.builder import build_graph
from refund_agent.graph.nodes import Deps
from refund_agent.guardrails.policy_gate import PolicyGate, today_utc
from refund_agent.infra.db import Database
from refund_agent.llm.factory import build_chat_model
from refund_agent.llm.gateway import ConcurrencyLimiter, LLMGateway
from refund_agent.observability.logging import setup_logging
from refund_agent.observability.tracing import setup_tracing
from refund_agent.resilience.retry import FaultInjector, ResilientCaller
from refund_agent.services.agent_service import AgentService
from refund_agent.services.approvals import ApprovalService
from refund_agent.services.refunds import RefundService
from refund_agent.services.runs import RunRepository
from refund_agent.tools.backends import EscalationQueue, OrderRepository, PaymentGateway, PolicyRetriever


@dataclass
class Container:
    settings: Settings
    db: Database
    orders: OrderRepository
    payments: PaymentGateway
    escalations: EscalationQueue
    refunds: RefundService
    approvals: ApprovalService
    runs: RunRepository
    gate: PolicyGate
    faults: FaultInjector
    llm: LLMGateway
    graph: Any
    service: AgentService
    redis: Any | None


async def _checkpointer(settings: Settings, db: Database, stack: AsyncExitStack) -> Any:
    if settings.checkpointer == "memory":
        return InMemorySaver()
    if db.is_postgres:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        conninfo = settings.database_url.replace("postgresql+psycopg://", "postgresql://").replace(
            "postgresql+asyncpg://", "postgresql://"
        )
        pool = AsyncConnectionPool(
            conninfo,
            max_size=10,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        await pool.open()
        stack.push_async_callback(pool.close)
        pg_saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await pg_saver.setup()
        return pg_saver
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    path = Path(settings.var_dir) / "checkpoints.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(path)))
    await saver.setup()
    return saver


@asynccontextmanager
async def build_container(
    settings: Settings,
    *,
    chat_model: BaseChatModel | None = None,
    clock: Callable[[], date] = today_utc,
    create_schema: bool | None = None,
) -> AsyncIterator[Container]:
    setup_logging(settings)
    setup_tracing(settings)
    settings.var_dir.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        db = Database(settings.database_url)
        stack.push_async_callback(db.dispose)
        # Postgres schema is owned by Alembic migrations; SQLite (dev/test) is created on the fly.
        if create_schema if create_schema is not None else not db.is_postgres:
            await db.create_all()

        redis = None
        if settings.redis_url:
            from redis.asyncio import from_url

            redis = from_url(settings.redis_url)  # type: ignore[no-untyped-call]
            stack.push_async_callback(redis.aclose)

        orders = OrderRepository(settings.orders_path)
        policy = PolicyRetriever.from_json(settings.policies_path)
        payments = PaymentGateway(settings.ledger_path)
        escalations = EscalationQueue(settings.escalations_path)
        refunds = RefundService(db, payments)
        approvals = ApprovalService(db)
        runs = RunRepository(db)
        gate = PolicyGate(
            approval_threshold=settings.approval_threshold,
            refund_window_days=settings.refund_window_days,
            clock=clock,
        )
        faults = FaultInjector(settings.faults)
        caller = ResilientCaller(settings, faults)
        llm = LLMGateway(
            chat_model or build_chat_model(settings),
            settings,
            ConcurrencyLimiter(settings.llm_max_concurrency, redis=redis),
        )
        deps = Deps(
            settings=settings,
            orders=orders,
            policy=policy,
            refunds=refunds,
            approvals=approvals,
            escalations=escalations,
            gate=gate,
            caller=caller,
            llm=llm,
        )
        graph = build_graph(deps, await _checkpointer(settings, db, stack))
        service = AgentService(
            db=db,
            runs=runs,
            approvals=approvals,
            escalations=escalations,
            graph=graph,
            max_steps=settings.max_steps,
        )
        yield Container(
            settings=settings,
            db=db,
            orders=orders,
            payments=payments,
            escalations=escalations,
            refunds=refunds,
            approvals=approvals,
            runs=runs,
            gate=gate,
            faults=faults,
            llm=llm,
            graph=graph,
            service=service,
            redis=redis,
        )
