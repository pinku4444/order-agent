"""Concurrency test against a running API.

Sends N parallel refund requests for distinct orders, plus K parallel requests for ONE order,
waits for them all, then checks:
  * every run reaches a final state,
  * the duplicated order was refunded exactly once,
  * (optional) a burst beyond the queue limit is rejected with 429.

Run the API with the deterministic model to test the infrastructure without a GPU:
    RA_LLM_PROVIDER=naive uv run refund-agent serve
    uv run python scripts/load_test.py
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from collections import Counter
from typing import Any

import httpx

HEADERS = {"X-API-Key": "dev-requester-key"}


async def submit(client: httpx.AsyncClient, message: str) -> httpx.Response:
    return await client.post("/v1/refund-requests", json={"message": message}, headers=HEADERS)


async def wait(client: httpx.AsyncClient, run_id: str, max_wait_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        body = (await client.get(f"/v1/runs/{run_id}", headers=HEADERS)).json()
        if body["status"] in ("completed", "failed", "awaiting_approval"):
            return dict(body)
        await asyncio.sleep(0.25)
    raise TimeoutError(run_id)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--distinct", type=int, default=15, help="requests for distinct orders")
    ap.add_argument("--same", type=int, default=5, help="parallel requests for one order")
    ap.add_argument("--burst", type=int, default=0, help="extra burst to provoke 429 (0 = skip)")
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()

    async with httpx.AsyncClient(base_url=args.url, timeout=30) as client:
        messages = [f"ORD-2{i:03d} arrived damaged, please refund." for i in range(args.distinct)]
        dup_order = f"ORD-2{args.distinct:03d}"
        messages += [f"{dup_order} arrived damaged, please refund." for _ in range(args.same)]

        t0 = time.perf_counter()
        responses = await asyncio.gather(*[submit(client, m) for m in messages])
        accepted = [r for r in responses if r.status_code == 202]
        print(
            f"submitted {len(messages)} requests in {time.perf_counter() - t0:.2f}s "
            f"-> {Counter(r.status_code for r in responses)}"
        )

        finals = await asyncio.gather(*[wait(client, r.json()["run_id"], args.timeout) for r in accepted])
        elapsed = time.perf_counter() - t0
        decisions = Counter((f["decision"] or {}).get("decision", f["status"]) for f in finals)
        dup_refunds = sum(
            1
            for f in finals
            if (f["decision"] or {}).get("order_id") == dup_order and f["decision"]["decision"] == "refunded"
        )
        print(
            f"all {len(finals)} runs finished in {elapsed:.1f}s ({len(finals) / elapsed * 60:.1f} runs/min)"
        )
        print(f"decisions: {dict(decisions)}; median steps {statistics.median(f['steps'] for f in finals)}")
        print(f"refunds for duplicated order {dup_order}: {dup_refunds}")

        ok = len(finals) == len(accepted) == len(messages) and dup_refunds == 1
        if args.burst:
            burst = await asyncio.gather(*[submit(client, "ORD-1001 broken") for _ in range(args.burst)])
            n429 = sum(r.status_code == 429 for r in burst)
            print(f"burst of {args.burst}: {n429} rejected with 429")
            ok = ok and n429 > 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
