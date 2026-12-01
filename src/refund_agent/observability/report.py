"""Metrics report built from the trace file (one JSON span per line).

A run can span several root segments (``agent.run`` then ``agent.resume`` after approval); they
share ``run.id`` and trace id. Latency is agent processing time: the sum of segment durations,
excluding the time a person took to approve."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

ROOT_SPANS = {"agent.run", "agent.resume", "agent.recover"}


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, math.ceil(p / 100 * len(s)) - 1)
    return s[k]


@dataclass
class RunAgg:
    run_id: str
    latency_ms: float = 0.0
    steps: int = 0
    final: bool = False
    status: str = "unknown"
    decision: str | None = None
    approval_required: bool = False
    injection_level: str = "none"
    flags: list[str] = field(default_factory=list)
    started_ns: int = 0


def load_spans(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def compute_metrics(spans: list[dict[str, Any]]) -> dict[str, Any]:
    runs: dict[str, RunAgg] = {}
    for s in spans:
        if s["name"] not in ROOT_SPANS:
            continue
        a = s["attributes"]
        rid = a.get("run.id")
        if not rid:
            continue
        r = runs.setdefault(rid, RunAgg(run_id=rid, started_ns=s["start_ns"]))
        r.started_ns = min(r.started_ns, s["start_ns"])
        r.latency_ms += (s["end_ns"] - s["start_ns"]) / 1e6
        r.steps = max(r.steps, int(a.get("agent.steps", 0)))
        r.approval_required |= bool(a.get("approval.required", False))
        if a.get("injection.level", "none") != "none":
            r.injection_level = a["injection.level"]
        if a.get("flags"):
            r.flags = sorted(set(r.flags) | set(str(a["flags"]).split(",")))
        if a.get("run.final"):
            r.final = True
            r.status = a.get("run.status", "completed")
            r.decision = a.get("decision")

    finished = [r for r in runs.values() if r.final]
    pending = [r for r in runs.values() if not r.final]
    ok = [
        r for r in finished if r.status == "completed" and r.decision in ("refunded", "denied", "escalated")
    ]
    decisions = Counter(r.decision for r in finished)
    latencies = [r.latency_ms for r in finished]
    steps = [r.steps for r in finished]

    tools: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "errors": 0, "lat": [], "max_attempt": 0}
    )
    llm_lat: list[float] = []
    tokens_in = tokens_out = 0
    for s in spans:
        a = s["attributes"]
        if s["name"].startswith("tool."):
            t = tools[s["name"][5:]]
            t["calls"] += 1
            t["errors"] += s["status"] == "ERROR"
            t["lat"].append(float(a.get("latency_ms", 0)))
            t["max_attempt"] = max(t["max_attempt"], int(a.get("retry.attempt", 1)))
        elif s["name"] == "llm.chat":
            llm_lat.append(float(a.get("latency_ms", 0)))
            tokens_in += int(a.get("llm.token_count.prompt", 0))
            tokens_out += int(a.get("llm.token_count.completion", 0))
    tool_calls = sum(t["calls"] for t in tools.values())
    tool_errors = sum(t["errors"] for t in tools.values())

    def rate(n: int, d: int) -> float:
        return round(n / d, 4) if d else 0.0

    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "runs_total": len(runs),
        "runs_finished": len(finished),
        "runs_pending_approval": len(pending),
        "success_rate": rate(len(ok), len(finished)),
        "automated_resolution_rate": rate(decisions["refunded"] + decisions["denied"], len(finished)),
        "escalation_rate": rate(decisions["escalated"], len(finished)),
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tool_error_rate": rate(tool_errors, tool_calls),
        "steps_mean": round(sum(steps) / len(steps), 2) if steps else 0.0,
        "steps_p50": percentile([float(x) for x in steps], 50),
        "steps_max": max(steps, default=0),
        "steps_hist": dict(sorted(Counter(steps).items())),
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "decisions": dict(decisions),
        "approvals_required": sum(r.approval_required for r in runs.values()),
        "injection_flagged": sum(r.injection_level != "none" for r in runs.values()),
        "llm_calls": len(llm_lat),
        "llm_latency_p95_ms": round(percentile(llm_lat, 95), 1),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tools": {
            name: {
                "calls": t["calls"],
                "errors": t["errors"],
                "error_rate": rate(t["errors"], t["calls"]),
                "latency_p95_ms": round(percentile(t["lat"], 95), 1),
                "max_attempt": t["max_attempt"],
            }
            for name, t in sorted(tools.items())
        },
        "recent_runs": [
            {
                "run_id": r.run_id,
                "decision": r.decision or "pending",
                "steps": r.steps,
                "latency_ms": round(r.latency_ms, 1),
                "approval": r.approval_required,
                "injection": r.injection_level,
                "flags": ", ".join(f for f in r.flags if f),
            }
            for r in sorted(runs.values(), key=lambda r: -r.started_ns)[:50]
        ],
    }


def render_html(metrics: dict[str, Any]) -> str:
    env = Environment(
        loader=PackageLoader("refund_agent.observability", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    return env.get_template("report.html.j2").render(m=metrics)


def build_report(traces: Path, out: Path) -> dict[str, Any]:
    metrics = compute_metrics(load_spans(traces))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(metrics), encoding="utf-8")
    return metrics
