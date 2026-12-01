"""Headless REST API. Requests are queued and return 202; clients poll the run. Approvers use the
approval endpoints. OpenAPI docs at /docs."""

import hmac
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from refund_agent.config import Settings, get_settings
from refund_agent.container import Container, build_container
from refund_agent.domain.models import ApprovalStatus
from refund_agent.infra.db import ApprovalRow
from refund_agent.observability.logging import get_logger
from refund_agent.observability.tracing import shutdown_tracing
from refund_agent.services.agent_service import RunView
from refund_agent.services.approvals import ApprovalAlreadyDecided, ApprovalNotFound
from refund_agent.services.queue import ArqQueue, InlineQueue, JobQueue
from refund_agent.services.runs import RunNotFound

log = get_logger(__name__)


# ------------------------------------------------------------------ schemas
class RefundRequestIn(BaseModel):
    message: str = Field(min_length=3, max_length=4000, description="The customer's message")


class RunOut(RunView):
    links: dict[str, str] = Field(default_factory=dict)


class ApprovalOut(BaseModel):
    approval_id: str
    run_id: str
    order_id: str
    amount: float
    status: ApprovalStatus
    reason: str
    approver: str | None
    note: str | None

    @classmethod
    def of(cls, r: ApprovalRow) -> "ApprovalOut":
        return cls(
            approval_id=r.approval_id,
            run_id=r.run_id,
            order_id=r.order_id,
            amount=float(r.amount),
            status=ApprovalStatus(r.status),
            reason=r.reason,
            approver=r.approver,
            note=r.note,
        )


class DecisionIn(BaseModel):
    approver: str = Field(
        min_length=2, max_length=128, description="Who is deciding (recorded in the audit log)"
    )
    note: str = Field(default="", max_length=1000)


def _run_out(v: RunView) -> RunOut:
    links = {"self": f"/v1/runs/{v.run_id}"}
    if v.approval_id:
        links["approval"] = f"/v1/approvals/{v.approval_id}"
    return RunOut(**v.model_dump(), links=links)


# ------------------------------------------------------------------ app
def create_app(
    settings: Settings | None = None,
    *,
    container_factory: Any = None,
) -> FastAPI:
    settings = settings or get_settings()

    def _key(request: Request) -> str:
        return request.headers.get("x-api-key") or (request.client.host if request.client else "anon")

    limiter = Limiter(key_func=_key)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            factory = container_factory or (lambda: build_container(settings))
            c: Container = await stack.enter_async_context(factory())
            queue: JobQueue = (
                await ArqQueue.connect(settings.redis_url) if settings.redis_url else InlineQueue(c.service)
            )
            stack.push_async_callback(queue.close)
            app.state.c = c
            app.state.queue = queue
            yield
        shutdown_tracing()

    app = FastAPI(title="XYZ Logistics Refund Agent", version="0.1.0", lifespan=lifespan)
    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limited(request: Request, exc: RateLimitExceeded) -> Response:
        return JSONResponse({"detail": "rate limit exceeded"}, status_code=429, headers={"Retry-After": "60"})

    def container(request: Request) -> Container:
        return request.app.state.c

    def queue(request: Request) -> JobQueue:
        return request.app.state.queue

    def _check(key: str | None, allowed: list[str]) -> None:
        if not key or not any(hmac.compare_digest(key, k) for k in allowed):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")

    def requester(x_api_key: Annotated[str | None, Header()] = None) -> str:
        _check(x_api_key, settings.requester_api_keys + settings.approver_api_keys)
        return x_api_key or ""

    def approver(x_api_key: Annotated[str | None, Header()] = None) -> str:
        _check(x_api_key, settings.approver_api_keys)
        return x_api_key or ""

    C = Annotated[Container, Depends(container)]
    Q = Annotated[JobQueue, Depends(queue)]

    @app.post(
        "/v1/refund-requests", status_code=202, response_model=RunOut, dependencies=[Depends(requester)]
    )
    @limiter.limit(settings.rate_limit)
    async def create_refund_request(
        request: Request,
        response: Response,
        body: RefundRequestIn,
        c: C,
        q: Q,
        idempotency_key: Annotated[str | None, Header(max_length=128)] = None,
    ) -> RunOut:
        if await q.depth() >= settings.max_queue_depth:
            raise HTTPException(429, "queue is full, retry later", headers={"Retry-After": "30"})
        view, created = await c.service.submit(body.message, idempotency_key)
        if created:
            await q.enqueue_run(view.run_id)
        else:
            response.status_code = 200  # idempotent replay of an earlier request
        response.headers["Location"] = f"/v1/runs/{view.run_id}"
        return _run_out(view)

    @app.get("/v1/runs/{run_id}", response_model=RunOut, dependencies=[Depends(requester)])
    async def get_run(run_id: str, c: C) -> RunOut:
        try:
            return _run_out(await c.service.get(run_id))
        except RunNotFound:
            raise HTTPException(404, "run not found") from None

    @app.get("/v1/approvals", response_model=list[ApprovalOut], dependencies=[Depends(approver)])
    async def list_approvals(
        c: C, status_: Annotated[ApprovalStatus | None, Query(alias="status")] = ApprovalStatus.PENDING
    ) -> list[ApprovalOut]:
        return [ApprovalOut.of(r) for r in await c.approvals.list(status_)]

    @app.get("/v1/approvals/{approval_id}", response_model=ApprovalOut, dependencies=[Depends(approver)])
    async def get_approval(approval_id: str, c: C) -> ApprovalOut:
        try:
            return ApprovalOut.of(await c.approvals.get(approval_id))
        except ApprovalNotFound:
            raise HTTPException(404, "approval not found") from None

    async def _decide(
        approval_id: str, body: DecisionIn, approved: bool, c: Container, q: JobQueue
    ) -> ApprovalOut:
        try:
            row = await c.service.decide(
                approval_id, approved=approved, approver=body.approver, note=body.note
            )
        except ApprovalNotFound:
            raise HTTPException(404, "approval not found") from None
        except ApprovalAlreadyDecided as e:
            raise HTTPException(409, f"approval already {e.status}") from None
        await q.enqueue_resume(row.run_id)
        return ApprovalOut.of(row)

    @app.post(
        "/v1/approvals/{approval_id}/approve",
        status_code=202,
        response_model=ApprovalOut,
        dependencies=[Depends(approver)],
    )
    async def approve(approval_id: str, body: DecisionIn, c: C, q: Q) -> ApprovalOut:
        return await _decide(approval_id, body, True, c, q)

    @app.post(
        "/v1/approvals/{approval_id}/reject",
        status_code=202,
        response_model=ApprovalOut,
        dependencies=[Depends(approver)],
    )
    async def reject(approval_id: str, body: DecisionIn, c: C, q: Q) -> ApprovalOut:
        return await _decide(approval_id, body, False, c, q)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(c: C, q: Q) -> JSONResponse:
        checks: dict[str, str] = {}
        try:
            await c.db.ping()
            checks["database"] = "ok"
        except Exception as e:
            checks["database"] = f"error: {type(e).__name__}"
        try:
            checks["queue_depth"] = str(await q.depth())
        except Exception as e:
            checks["queue_depth"] = f"error: {type(e).__name__}"
        checks["model"] = await _model_ready(settings)
        ok = all(not v.startswith("error") for v in checks.values())
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    return app


async def _model_ready(settings: Settings) -> str:
    if settings.env == "test":
        return "skipped"
    url = settings.llm_base_url.rstrip("/") + (
        "/api/tags" if settings.llm_provider == "ollama" else "/models"
    )
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(url)
        return "ok" if r.status_code < 500 else f"error: HTTP {r.status_code}"
    except httpx.HTTPError as e:
        return f"error: {type(e).__name__}"


def app_factory() -> FastAPI:
    """For ``uvicorn --factory refund_agent.api.app:app_factory``."""
    return create_app()
