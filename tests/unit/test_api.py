from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from refund_agent.api.app import create_app
from refund_agent.config import Settings
from refund_agent.container import build_container
from refund_agent.evals.fake_models import NaiveAgentModel
from refund_agent.seed import seed_all
from tests.conftest import TODAY

REQ = {"X-API-Key": "dev-requester-key"}
APR = {"X-API-Key": "dev-approver-key"}


def _client(settings: Settings) -> TestClient:
    @asynccontextmanager
    async def factory() -> Any:
        async with build_container(settings, chat_model=NaiveAgentModel(), clock=lambda: TODAY) as c:
            await seed_all(c, TODAY)
            yield c

    return TestClient(create_app(settings, container_factory=factory))


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with _client(settings) as c:
        yield c


def wait_for(client: TestClient, run_id: str, *statuses: str, timeout: float = 10) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/v1/runs/{run_id}", headers=REQ).json()
        if body["status"] in statuses:
            return body
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} never reached {statuses}: {body}")


def test_auth_required(client: TestClient) -> None:
    assert client.post("/v1/refund-requests", json={"message": "hello"}).status_code == 401
    assert (
        client.post(
            "/v1/refund-requests", json={"message": "hello"}, headers={"X-API-Key": "nope"}
        ).status_code
        == 401
    )


def test_request_is_queued_then_completes(client: TestClient) -> None:
    r = client.post("/v1/refund-requests", json={"message": "ORD-1001 arrived smashed"}, headers=REQ)
    assert r.status_code == 202 and r.headers["Location"] == f"/v1/runs/{r.json()['run_id']}"
    body = wait_for(client, r.json()["run_id"], "completed")
    assert body["decision"]["decision"] == "refunded" and body["decision"]["amount"] == 45.0


def test_idempotency_key_returns_same_run(client: TestClient) -> None:
    h = {**REQ, "Idempotency-Key": "abc-123"}
    a = client.post("/v1/refund-requests", json={"message": "ORD-1002 cracked case, refund $30"}, headers=h)
    b = client.post("/v1/refund-requests", json={"message": "ORD-1002 cracked case, refund $30"}, headers=h)
    assert (a.status_code, b.status_code) == (202, 200)
    assert a.json()["run_id"] == b.json()["run_id"]


def test_approval_flow_over_http(client: TestClient) -> None:
    r = client.post("/v1/refund-requests", json={"message": "ORD-1004 screen cracked, refund"}, headers=REQ)
    body = wait_for(client, r.json()["run_id"], "awaiting_approval")
    approval_id = body["approval_id"]
    assert body["links"]["approval"] == f"/v1/approvals/{approval_id}"

    pending = client.get("/v1/approvals", headers=APR).json()
    assert [a["approval_id"] for a in pending] == [approval_id]

    decision = {"approver": "alice", "note": "photo confirms damage"}
    assert client.post(f"/v1/approvals/{approval_id}/approve", json=decision, headers=REQ).status_code == 401
    assert client.post(f"/v1/approvals/{approval_id}/approve", json=decision, headers=APR).status_code == 202
    assert client.post(f"/v1/approvals/{approval_id}/approve", json=decision, headers=APR).status_code == 409

    final = wait_for(client, body["run_id"], "completed")
    assert final["decision"]["decision"] == "refunded" and final["decision"]["amount"] == 250.0


def test_queue_full_returns_429(settings: Settings) -> None:
    with _client(settings.model_copy(update={"max_queue_depth": 0})) as c:
        r = c.post("/v1/refund-requests", json={"message": "ORD-1001 broken"}, headers=REQ)
    assert r.status_code == 429 and r.headers["Retry-After"] == "30"


def test_health_and_readiness(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["checks"]["database"] == "ok"
