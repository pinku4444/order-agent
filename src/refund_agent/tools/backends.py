"""Mock back-end systems, each backed by a JSON file: order system, policy search, payment provider,
human escalation queue. Each sits behind a small class so a real integration can replace it."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Okapi

from refund_agent.domain.models import EscalationTicket, Order, PolicyPassage
from refund_agent.infra.json_store import JsonStore


class OrderNotFound(Exception):
    pass


class OrderRepository:
    def __init__(self, path: Path) -> None:
        self._store = JsonStore(path, default={"orders": []})

    def get(self, order_id: str) -> Order:
        for raw in self._store.read()["orders"]:
            if raw["order_id"] == order_id:
                return Order.model_validate(raw)
        raise OrderNotFound(order_id)


def _tokenize(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if len(t) > 1]


class PolicyRetriever(BaseRetriever):
    """BM25 keyword retriever over refund-policy passages. Deterministic and needs no embedding
    model; it is a LangChain ``BaseRetriever``, so a vector retriever can replace it later."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    passages: list[PolicyPassage]
    k: int = 3
    _bm25: BM25Okapi = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._bm25 = BM25Okapi([_tokenize(f"{p.title} {p.text}") for p in self.passages])

    @classmethod
    def from_json(cls, path: Path, k: int = 3) -> PolicyRetriever:
        data = JsonStore(path, default={"passages": []}).read()
        return cls(passages=[PolicyPassage.model_validate(p) for p in data["passages"]], k=k)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(scores, self.passages, strict=True), key=lambda x: -x[0])
        hits = [(s, p) for s, p in ranked if s > 0][: self.k] or ranked[:1]
        return [
            Document(
                page_content=p.text, metadata={"id": p.id, "title": p.title, "score": round(float(s), 3)}
            )
            for s, p in hits
        ]


class PaymentError(Exception):
    """Transient payment-provider failure (safe to retry with the same idempotency key)."""


class PaymentGateway:
    """Mock payment provider with Stripe-style idempotency keys: a repeated key returns the
    original payment instead of paying again."""

    def __init__(self, path: Path) -> None:
        self._store = JsonStore(path, default={"payments": []})

    def pay(
        self, *, order_id: str, amount: Decimal, idempotency_key: str, metadata: dict[str, str] | None = None
    ) -> tuple[str, bool]:
        def _apply(data: dict[str, Any]) -> tuple[str, bool]:
            for p in data["payments"]:
                if p["idempotency_key"] == idempotency_key:
                    return p["payment_id"], True
            payment_id = f"pay_{uuid.uuid4().hex[:12]}"
            data["payments"].append(
                {
                    "payment_id": payment_id,
                    "idempotency_key": idempotency_key,
                    "order_id": order_id,
                    "amount": str(amount),
                    "metadata": metadata or {},
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
            return payment_id, False

        return self._store.update(_apply)

    def find(self, idempotency_key: str) -> dict[str, Any] | None:
        return next(
            (p for p in self._store.read()["payments"] if p["idempotency_key"] == idempotency_key), None
        )

    def payments(self) -> list[dict[str, Any]]:
        return list(self._store.read()["payments"])

    def reset(self) -> None:
        self._store.write({"payments": []})


class EscalationQueue:
    """Mock human-support queue."""

    def __init__(self, path: Path) -> None:
        self._store = JsonStore(path, default={"tickets": []})

    def create(self, *, run_id: str, order_id: str | None, reason: str) -> EscalationTicket:
        def _apply(data: dict[str, Any]) -> EscalationTicket:
            # one open ticket per run: escalating twice in a run must not open two cases
            for t in data["tickets"]:
                if t["run_id"] == run_id:
                    return EscalationTicket.model_validate(t)
            ticket = EscalationTicket(
                ticket_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
                run_id=run_id,
                order_id=order_id,
                reason=reason,
                created_at=datetime.now(UTC),
            )
            data["tickets"].append(ticket.model_dump(mode="json"))
            return ticket

        return self._store.update(_apply)

    def for_run(self, run_id: str) -> EscalationTicket | None:
        for t in self._store.read()["tickets"]:
            if t["run_id"] == run_id:
                return EscalationTicket.model_validate(t)
        return None

    def reset(self) -> None:
        self._store.write({"tickets": []})
