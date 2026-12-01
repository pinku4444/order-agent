"""Command-line interface (headless). ``uv run refund-agent --help``"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from refund_agent.config import PROJECT_ROOT, get_settings
from refund_agent.container import Container, build_container
from refund_agent.domain.models import ApprovalStatus, RunStatus
from refund_agent.guardrails.policy_gate import today_utc
from refund_agent.observability.tracing import shutdown_tracing
from refund_agent.services.agent_service import RunView
from refund_agent.services.approvals import ApprovalAlreadyDecided, ApprovalNotFound

app = typer.Typer(no_args_is_help=True, add_completion=False, help="XYZ Logistics refund agent")
approvals_app = typer.Typer(no_args_is_help=True, help="Review refunds waiting for approval")
app.add_typer(approvals_app, name="approvals")
console = Console()


def _with_container[T](fn: Callable[[Container], Awaitable[T]], **kw: Any) -> T:
    async def main() -> T:
        async with build_container(get_settings(), **kw) as c:
            return await fn(c)

    try:
        return asyncio.run(main())
    finally:
        shutdown_tracing()


def _print_run(v: RunView, as_json: bool = False) -> None:
    if as_json:
        console.print_json(v.model_dump_json())
        return
    color = {"refunded": "green", "denied": "yellow", "escalated": "red"}
    console.print(f"[bold]run[/bold] {v.run_id}  status=[bold]{v.status.value}[/bold]  steps={v.steps}")
    if v.decision:
        d = v.decision["decision"]
        console.print(
            f"[bold {color.get(d, 'white')}]{d}[/]  amount={v.decision.get('amount')}  "
            f"order={v.decision.get('order_id')}"
        )
        console.print(f"reason: {v.decision['reason']}")
        console.print_json(json.dumps({k: v.decision[k] for k in ("decision", "amount", "reason")}))
    if v.status == RunStatus.AWAITING_APPROVAL:
        console.print(
            f"[bold cyan]awaiting approval[/] {v.approval_id}  "
            f"→ refund-agent approvals approve {v.approval_id} --approver <name>"
        )


@app.command()
def seed(
    reset_db: Annotated[bool, typer.Option("--reset-db/--keep-db", help="Drop and recreate tables")] = True,
) -> None:
    """(Re)load mock data: orders, empty ledger and escalation queue, pre-existing refunds."""
    from refund_agent.seed import seed_all

    async def go(c: Container) -> None:
        await seed_all(c, today_utc(), reset_db=reset_db)

    _with_container(go)
    console.print("[green]seeded[/green] orders, policies, ledger, escalations and database")


@app.command()
def run(
    message: Annotated[str, typer.Argument(help="The customer's message")],
    approve_inline: Annotated[
        bool, typer.Option("--approve-inline", help="Ask for approval here if needed")
    ] = False,
    approver: Annotated[str, typer.Option(help="Name recorded for an inline approval")] = "cli-supervisor",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Handle one refund request in-process."""

    async def go(c: Container) -> RunView:
        v = await c.service.handle(message)
        if v.status == RunStatus.AWAITING_APPROVAL and approve_inline and v.approval_id:
            a = await c.approvals.get(v.approval_id)
            _print_run(v)
            ok = typer.confirm(f"Approve refund of {a.amount} for {a.order_id}? ({a.reason})", default=False)
            note = typer.prompt("Note (optional)", default="", show_default=False)
            await c.service.decide(v.approval_id, approved=ok, approver=approver, note=note)
            v = await c.service.resume(v.run_id)
        return v

    _print_run(_with_container(go), as_json)


@app.command("show")
def show_run(run_id: str, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Show a run's status and result."""
    _print_run(_with_container(lambda c: c.service.get(run_id)), as_json)


@approvals_app.command("list")
def approvals_list(
    all_: Annotated[bool, typer.Option("--all", help="Include decided approvals")] = False,
) -> None:
    rows = _with_container(lambda c: c.approvals.list(None if all_ else ApprovalStatus.PENDING))
    t = Table("approval", "run", "order", "amount", "status", "approver", "reason")
    for r in rows:
        t.add_row(r.approval_id, r.run_id, r.order_id, str(r.amount), r.status, r.approver or "", r.reason)
    console.print(t if rows else "[dim]no approvals[/dim]")


def _decide(approval_id: str, approved: bool, approver: str, note: str) -> None:
    async def go(c: Container) -> RunView:
        row = await c.service.decide(approval_id, approved=approved, approver=approver, note=note)
        return await c.service.resume(row.run_id)

    try:
        _print_run(_with_container(go))
    except ApprovalNotFound:
        console.print(f"[red]no approval {approval_id}[/red]")
        raise typer.Exit(1) from None
    except ApprovalAlreadyDecided as e:
        console.print(f"[yellow]{e}[/yellow]")
        raise typer.Exit(1) from None


@approvals_app.command("approve")
def approvals_approve(
    approval_id: str, approver: Annotated[str, typer.Option(prompt=True)], note: str = ""
) -> None:
    """Approve a pending refund; the paused run resumes and pays."""
    _decide(approval_id, True, approver, note)


@approvals_app.command("reject")
def approvals_reject(
    approval_id: str, approver: Annotated[str, typer.Option(prompt=True)], note: str = ""
) -> None:
    """Reject a pending refund; the run finishes as denied."""
    _decide(approval_id, False, approver, note)


@app.command("eval")
def eval_(
    model: Annotated[
        str, typer.Option(help="'local' (configured LLM) or 'naive' (deterministic fake)")
    ] = "local",
    repeat: Annotated[int, typer.Option(help="Run each scenario N times")] = 1,
    scenarios: Annotated[Path, typer.Option()] = PROJECT_ROOT / "tests" / "scenarios",
    only: Annotated[str | None, typer.Option(help="Comma-separated scenario ids")] = None,
) -> None:
    """Run the scenario suite and print a pass/fail table (traces go to the trace file)."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from refund_agent.evals.fake_models import NaiveAgentModel
    from refund_agent.evals.runner import ScenarioResult, load_scenarios, run_scenario
    from refund_agent.observability.tracing import setup_tracing

    spans = InMemorySpanExporter()
    setup_tracing(get_settings(), extra_exporter=spans)

    items = load_scenarios(scenarios)
    if only:
        wanted = set(only.split(","))
        items = [s for s in items if s.id in wanted]

    async def go(c: Container) -> list[ScenarioResult]:
        out = []
        for sc in items:
            for i in range(repeat):
                r = await run_scenario(c, sc, today_utc(), spans)
                d = r.runs[-1].decision or {}
                mark = "[green]PASS[/]" if r.passed else "[red]FAIL[/]"
                console.print(
                    f"{mark} {sc.id} #{i + 1} {sc.title}: {d.get('decision')} {d.get('amount') or ''} "
                    f"{'; '.join(r.failures)}"
                )
                out.append(r)
        return out

    kw = {"chat_model": NaiveAgentModel()} if model == "naive" else {}
    results = _with_container(go, **kw)
    passed = sum(r.passed for r in results)
    console.print(f"\n[bold]{passed}/{len(results)} passed[/bold] ({passed / max(len(results), 1):.0%})")
    by_sc: dict[str, list[bool]] = {}
    for r in results:
        by_sc.setdefault(r.scenario.id, []).append(r.passed)
    if repeat > 1:
        t = Table("scenario", "pass rate")
        for sid, oks in by_sc.items():
            t.add_row(sid, f"{sum(oks)}/{len(oks)}")
        console.print(t)
    if passed < len(results):
        raise typer.Exit(1)


@app.command()
def report(
    traces: Annotated[Path | None, typer.Option(help="Trace JSONL file")] = None,
    out: Annotated[Path, typer.Option(help="Output HTML file")] = PROJECT_ROOT / "reports" / "report.html",
) -> None:
    """Build the metrics report (success rate, tool errors, steps, escalations, p95 latency)."""
    from refund_agent.observability.report import build_report

    path = traces or get_settings().traces_file
    if path is None:
        console.print("[red]no trace file configured (RA_TRACES_FILE)[/red]")
        raise typer.Exit(1)
    m = build_report(path, out)
    t = Table("metric", "value")
    t.add_row("runs (finished / awaiting approval)", f"{m['runs_finished']} / {m['runs_pending_approval']}")
    t.add_row("success rate", f"{m['success_rate']:.1%}")
    t.add_row("tool-error rate", f"{m['tool_error_rate']:.1%} ({m['tool_errors']}/{m['tool_calls']})")
    t.add_row("steps per run (mean / max)", f"{m['steps_mean']} / {m['steps_max']}")
    t.add_row("escalation rate", f"{m['escalation_rate']:.1%}")
    t.add_row("p95 latency", f"{m['latency_p95_ms']:.0f} ms")
    console.print(t)
    console.print(f"report written to [bold]{out}[/bold]")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, workers: int = 1) -> None:
    """Run the REST API."""
    import uvicorn

    uvicorn.run("refund_agent.api.app:app_factory", factory=True, host=host, port=port, workers=workers)


@app.command()
def worker() -> None:
    """Run a queue worker (needs RA_REDIS_URL)."""
    from arq import run_worker

    from refund_agent.worker import WorkerSettings

    run_worker(WorkerSettings)  # type: ignore[arg-type]


if __name__ == "__main__":
    app()
