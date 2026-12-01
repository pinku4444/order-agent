"""Materialise mock data: orders.json (real dates from relative seed), empty ledger/escalations,
fresh database tables, and pre-existing refunds."""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from refund_agent.container import Container
from refund_agent.infra.json_store import JsonStore


def materialize_orders(seed_path: Path, out_path: Path, today: date) -> list[dict[str, Any]]:
    seed = json.loads(seed_path.read_text())
    orders: list[dict[str, Any]] = []
    seed_refunds: list[dict[str, Any]] = []
    for o in seed["orders"]:
        rec = {k: v for k, v in o.items() if not k.endswith("_days_ago") and k != "seed_refund"}
        rec["order_date"] = (today - timedelta(days=o["ordered_days_ago"])).isoformat()
        d = o.get("delivered_days_ago")
        rec["delivery_date"] = (today - timedelta(days=d)).isoformat() if d is not None else None
        orders.append(rec)
        if o.get("seed_refund"):
            seed_refunds.append({"order_id": o["order_id"], "amount": o["seed_refund"]})
    lt = seed.get("load_test_orders")
    if lt:
        for i in range(lt["count"]):
            orders.append(
                {
                    "order_id": f"{lt['prefix']}{i:03d}",
                    "customer_id": f"C-9{i:03d}",
                    "status": "delivered",
                    "amount_paid": lt["amount_paid"],
                    "currency": "USD",
                    "category": "home_goods",
                    "order_date": (today - timedelta(days=lt["delivered_days_ago"] + 3)).isoformat(),
                    "delivery_date": (today - timedelta(days=lt["delivered_days_ago"])).isoformat(),
                    "notes": "",
                }
            )
    JsonStore(out_path, default={}).write({"orders": orders})
    return seed_refunds


async def seed_all(c: Container, today: date, *, reset_db: bool = True) -> None:
    s = c.settings
    seed_refunds = materialize_orders(s.data_dir / "orders.seed.json", s.orders_path, today)
    c.payments.reset()
    c.escalations.reset()
    if reset_db:
        await c.db.drop_all()
        await c.db.create_all()
    for r in seed_refunds:
        await c.refunds.execute(
            order_id=r["order_id"], amount=Decimal(r["amount"]), run_id="seed", actor="seed"
        )
