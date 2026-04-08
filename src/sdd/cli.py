"""SDD CLI — Multi-CLI Specification Orchestrator."""

from __future__ import annotations

import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .compiler import compile_report
from .rounds import (
    ROUND_PHASES,
    check_outputs,
    collect_and_route,
    generate_prompts,
    write_answers,
)
from .runner import run_all_agents
from .session import (
    create_session,
    get_agent_ids,
    load_identity,
    load_session,
    next_phase,
)

app = typer.Typer(
    name="sdd",
    help="Multi-CLI Specification Orchestrator — structured spec development "
    "with Claude, Codex, and Gemini.",
    add_completion=False,
)
console = Console()

PHASE_LABELS: dict[str, str] = {
    "questions": "QUESTIONS",
    "plan": "PLAN (blind)",
    "review": "REVIEW (blind)",
    "revise": "REVISE",
    "judge": "JUDGE",
    "final": "DEFINITIVE SPEC",
}

PHASE_DESCRIPTIONS: dict[str, str] = {
    "questions": "Agents read the task and ask clarifying questions",
    "plan": "Each agent produces a full specification independently (blind)",
    "review": "Each agent critiques the two plans it didn't write (blind)",
    "revise": "Each agent revises their spec based on the critiques received",
    "judge": "Each agent ranks all 3 revised specs and picks a winner",
    "final": "Identities revealed — each agent produces their definitive spec",
}

SPINNER_CHARS = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


# ---------------------------------------------------------------------------
# Global option: --session / -s
# ---------------------------------------------------------------------------

_session_override: Optional[str] = None


@app.callback()
def _global_options(
    session: Optional[str] = typer.Option(
        None, "--session", "-s", help="Path to session directory (auto-detected if omitted)"
    ),
) -> None:
    global _session_override
    _session_override = session


def _load() -> tuple[Path, "SessionState"]:  # noqa: F821
    override = Path(_session_override) if _session_override else None
    return load_session(override)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fmt_elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def _build_agent_table(
    agent_statuses: dict[str, dict],
    identity: dict,
    phase: str,
    round_num: int,
    total_rounds: int,
    run_start: float,
) -> Table:
    """Build a Rich table showing live agent status."""
    elapsed = time.monotonic() - run_start
    tick = int(elapsed * 8) % len(SPINNER_CHARS)
    label = PHASE_LABELS.get(phase, phase.upper())

    table = Table(
        title=f"Round {round_num}/{total_rounds - 1}: {label}  "
        f"[dim]({_fmt_elapsed(elapsed)} elapsed)[/dim]",
        show_lines=False,
        padding=(0, 1),
    )
    table.add_column("Agent", style="cyan", min_width=10)
    table.add_column("Tool", min_width=8)
    table.add_column("Status", min_width=30)
    table.add_column("Time", justify="right", min_width=8)

    for aid, st_info in sorted(agent_statuses.items()):
        name = identity[aid]
        st = st_info["status"]
        if st == "running":
            spinner = SPINNER_CHARS[tick]
            status_text = Text(f"{spinner} running...", style="yellow")
            elapsed_agent = time.monotonic() - st_info["start_time"]
            time_text = Text(_fmt_elapsed(elapsed_agent), style="dim")
        elif st == "done":
            out_size = st_info.get("output_size", 0)
            status_text = Text(f"done ({out_size:,} bytes)", style="green")
            time_text = Text(_fmt_elapsed(st_info["elapsed"]), style="green")
        elif st == "failed":
            err = st_info.get("error", "unknown error")[:50]
            status_text = Text(f"FAILED: {err}", style="red")
            time_text = Text(_fmt_elapsed(st_info["elapsed"]), style="red")
        else:
            status_text = Text("waiting", style="dim")
            time_text = Text("-", style="dim")

        table.add_row(aid, name, status_text, time_text)

    return table


def _run_round_live(
    session_dir: Path,
    state,
    phase: str,
    info: dict,
    identity: dict,
    agent_ids: list[str],
    timeout: int,
    total_rounds: int,
) -> list[dict]:
    """Run all agents for a round with a live-updating table. Returns results."""
    round_num = info["round"]
    lock = threading.Lock()
    agent_statuses: dict[str, dict] = {
        aid: {"status": "waiting"} for aid in agent_ids
    }
    run_start = time.monotonic()

    def on_start(agent_name: str) -> None:
        with lock:
            for aid in agent_ids:
                if identity[aid] == agent_name:
                    agent_statuses[aid] = {
                        "status": "running",
                        "start_time": time.monotonic(),
                    }

    def on_finish(result: dict) -> None:
        with lock:
            for aid in agent_ids:
                if identity[aid] == result["agent"]:
                    if result["success"]:
                        out_file = session_dir / aid / info["output"]
                        out_size = (
                            out_file.stat().st_size if out_file.exists() else 0
                        )
                        agent_statuses[aid] = {
                            "status": "done",
                            "elapsed": result["elapsed"],
                            "output_size": out_size,
                        }
                    else:
                        err = result.get("error") or result.get("stderr", "")[:80]
                        agent_statuses[aid] = {
                            "status": "failed",
                            "elapsed": result["elapsed"],
                            "error": err,
                        }

    results_holder: list[dict] = []

    def _run() -> None:
        r = run_all_agents(
            session_dir, state, info["prompt"], timeout,
            on_start=on_start, on_finish=on_finish,
            phase=phase, expected_output=info["output"],
        )
        results_holder.extend(r)

    runner_thread = threading.Thread(target=_run, daemon=True)
    runner_thread.start()

    with Live(console=console, refresh_per_second=8) as live:
        while runner_thread.is_alive():
            with lock:
                table = _build_agent_table(
                    agent_statuses, identity, phase,
                    round_num, total_rounds, run_start,
                )
            live.update(table)
            time.sleep(0.125)
        # Final update
        with lock:
            table = _build_agent_table(
                agent_statuses, identity, phase,
                round_num, total_rounds, run_start,
            )
        live.update(table)

    runner_thread.join()
    return results_holder


def _check_results_and_outputs(
    results: list[dict],
    session_dir: Path,
    state,
    phase: str,
    info: dict,
    identity: dict,
    agent_ids: list[str],
) -> None:
    """Check agent results and output files. Raises typer.Exit(1) on failure."""
    # Check for failures
    any_failed = False
    for r in results:
        if r.get("timeout_recovered"):
            name = identity[r["agent_id"]]
            console.print(
                f"  [yellow]{name}: timed out but output file exists "
                f"— treating as success[/yellow]"
            )
        elif not r["success"]:
            aid = r["agent_id"]
            name = identity[aid]
            err = r.get("error") or r.get("stderr", "")[:200]
            log = r.get("log_file", "")
            console.print(f"  [red]FAILED {name}:[/red] {err}")
            if log:
                console.print(f"    Log: [dim]{log}[/dim]")
            any_failed = True

    if any_failed:
        console.print(
            f"\n[red bold]Some agents failed.[/red bold] "
            f"Logs: [dim]{session_dir / 'logs'}[/dim]\n"
            "Fix the issue and resume with [bold]sdd resume[/bold]"
        )
        raise typer.Exit(1)

    # Verify outputs exist
    _, state = load_session(session_dir)
    result = check_outputs(session_dir, state)
    if not result["complete"]:
        missing_names = [identity[m] for m in result["missing"]]
        console.print(f"  [red]Missing outputs from:[/red] {', '.join(missing_names)}")
        console.print("  Agents returned OK but didn't write output files.")
        log_dir = session_dir / "logs"
        if log_dir.exists():
            console.print(f"  Check logs: [bold]{log_dir}[/bold]")
            for log_file in sorted(log_dir.glob(f"*_{phase}_*.log")):
                console.print(f"    [dim]{log_file.name}[/dim]")
        console.print("  Resume with [bold]sdd resume[/bold]")
        raise typer.Exit(1)


def _run_phase(
    session_dir: Path,
    phase: str,
    identity: dict,
    agent_ids: list[str],
    timeout: int,
    total_rounds: int,
) -> float:
    """Run a single phase end-to-end: prompts → agents → check → collect.

    Returns elapsed time for the round.
    """
    _, state = load_session(session_dir)
    info = ROUND_PHASES[phase]
    round_num = info["round"]
    label = PHASE_LABELS.get(phase, phase.upper())
    desc = PHASE_DESCRIPTIONS.get(phase, "")

    console.print()
    console.rule(
        f"[bold yellow]Round {round_num}/{total_rounds - 1}: {label}[/bold yellow]"
    )
    console.print(f"  [dim]{desc}[/dim]")

    # 1. Generate prompts (skip if already written for this phase)
    prompt_file = session_dir / agent_ids[0] / info["prompt"]
    if not prompt_file.exists():
        generate_prompts(session_dir, state, phase)
    console.print(f"  Prompts: [cyan]{info['prompt']}[/cyan]")

    # 2. Check if outputs already exist (e.g. from a previous partial run)
    _, state = load_session(session_dir)
    existing = check_outputs(session_dir, state)
    if existing["complete"]:
        console.print("  [green]All outputs already present — skipping agent run[/green]")
    else:
        if existing["collected"]:
            names = [identity[a] for a in existing["collected"]]
            console.print(f"  Already have outputs from: [green]{', '.join(names)}[/green]")
            names_missing = [identity[a] for a in existing["missing"]]
            console.print(f"  Still need: [yellow]{', '.join(names_missing)}[/yellow]")

        # Run agents — use per-phase timeout if available
        phase_timeout = info.get("timeout", timeout)
        console.print(
            f"  Launching {len(agent_ids)} agents in parallel "
            f"(timeout {_fmt_elapsed(phase_timeout)})...\n"
        )

        t_start = time.monotonic()
        results = _run_round_live(
            session_dir, state, phase, info, identity,
            agent_ids, phase_timeout, total_rounds,
        )
        round_elapsed = time.monotonic() - t_start

        console.print(
            f"\n  Agents finished in [bold]{_fmt_elapsed(round_elapsed)}[/bold]"
        )

        # Check results
        _, state = load_session(session_dir)
        _check_results_and_outputs(
            results, session_dir, state, phase, info, identity, agent_ids,
        )

    # Show output sizes
    console.print("  Outputs:")
    for aid in agent_ids:
        out_file = session_dir / aid / info["output"]
        if out_file.exists():
            size = out_file.stat().st_size
            console.print(
                f"    {identity[aid]:>8}: "
                f"[green]{size:,} bytes[/green]  ({aid}/{info['output']})"
            )

    # Q&A pause (only for questions round)
    if phase == "questions":
        # Check if answers already written
        answers_exist = all(
            (session_dir / aid / "r0_answers.md").exists() for aid in agent_ids
        )
        if not answers_exist:
            _interactive_qa(session_dir, state)
        else:
            console.print("  [green]Answers already provided — skipping Q&A[/green]")

    # Collect & route (skip if already collected)
    _, state = load_session(session_dir)
    round_key = f"r{info['round']}_{phase}"
    if round_key not in state.rounds_completed:
        collect_and_route(session_dir, state)

    t_elapsed = time.monotonic() - (t_start if 't_start' in dir() else time.monotonic())
    console.print(
        f"\n  [green bold]Round {round_num} complete[/green bold]"
    )
    return t_elapsed


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def init(
    folder: str = typer.Argument(..., help="Path to the project/task folder"),
    agents: str = typer.Option(
        "claude,codex,gemini", help="Comma-separated list of agents"
    ),
) -> None:
    """Create a new SDD session from a project folder."""
    agent_list = [a.strip().lower() for a in agents.split(",")]
    session_dir = create_session(folder, agent_list)

    console.print(Panel(f"[bold]Session created:[/bold] {session_dir.name}", style="green"))

    identity = load_identity(session_dir)
    table = Table(title="Agent Assignment (randomised)")
    table.add_column("ID", style="cyan")
    table.add_column("Tool", style="bold")
    for k, v in identity.items():
        if k.startswith("agent_"):
            table.add_row(k, v)
    console.print(table)
    console.print("\nNext: [bold]sdd round questions[/bold] or [bold]sdd go .[/bold]")


@app.command(name="round")
def round_cmd(
    phase: str = typer.Argument(
        ..., help="Phase: questions|plan|review|revise|judge|final"
    ),
) -> None:
    """Generate prompts for the given round phase."""
    if phase not in ROUND_PHASES:
        console.print(f"[red]Unknown phase:[/red] {phase}")
        console.print(f"Valid phases: {', '.join(ROUND_PHASES)}")
        raise typer.Exit(1)

    session_dir, state = _load()
    generate_prompts(session_dir, state, phase)

    info = ROUND_PHASES[phase]
    label = PHASE_LABELS.get(phase, phase.upper())
    console.print(Panel(f"Prompts written for [bold]{label}[/bold]", style="blue"))
    console.print(f"  Prompt file: [cyan]{info['prompt']}[/cyan]")
    console.print(f"  Expected output: [cyan]{info['output']}[/cyan]")
    console.print("\nNext: [bold]sdd run[/bold], then [bold]sdd collect[/bold]")


@app.command()
def run(
    timeout: int = typer.Option(600, help="Timeout per agent in seconds"),
) -> None:
    """Run all agents in parallel for the current round."""
    session_dir, state = _load()

    if not state.current_round:
        console.print("[red]No round in progress. Run 'sdd round <phase>' first.[/red]")
        raise typer.Exit(1)

    phase = state.current_round.split("_", 1)[1]
    info = ROUND_PHASES[phase]
    label = PHASE_LABELS.get(phase, phase.upper())

    console.print(f"Running agents for [bold]{label}[/bold] (timeout {timeout}s)...")
    results = run_all_agents(
        session_dir, state, info["prompt"], timeout,
        phase=phase, expected_output=info["output"],
    )

    identity = load_identity(session_dir)
    for r in results:
        aid = r["agent_id"]
        name = identity[aid]
        if r.get("timeout_recovered"):
            icon = "[yellow]OK (timed out but output exists)[/yellow]"
        elif r["success"]:
            out_file = session_dir / aid / info["output"]
            size = out_file.stat().st_size if out_file.exists() else 0
            icon = f"[green]OK[/green] ({size:,} bytes, {r['elapsed']:.0f}s)"
        else:
            err = r.get("error") or r.get("stderr", "")[:120]
            log = r.get("log_file", "")
            icon = f"[red]FAIL[/red] {err}"
            if log:
                icon += f"\n    Log: [dim]{log}[/dim]"
        console.print(f"  {aid} ({name}): {icon}")

    console.print("\nNext: [bold]sdd collect[/bold]")


@app.command()
def collect() -> None:
    """Check for outputs and route files for the next round."""
    session_dir, state = _load()

    if not state.current_round:
        console.print("[red]No round in progress.[/red]")
        raise typer.Exit(1)

    phase = state.current_round.split("_", 1)[1]
    label = PHASE_LABELS.get(phase, phase.upper())

    result = check_outputs(session_dir, state)
    if not result["complete"]:
        identity = load_identity(session_dir)
        names = [identity[m] for m in result["missing"]]
        console.print(f"[yellow]Waiting for outputs from:[/yellow] {', '.join(names)}")
        console.print("Run agents or check their output files, then try again.")
        raise typer.Exit(1)

    if phase == "questions":
        _interactive_qa(session_dir, state)

    collect_and_route(session_dir, state)
    console.print(Panel(f"Round [bold]{label}[/bold] collected and routed", style="green"))

    nxt = next_phase(state)
    if nxt:
        nxt_label = PHASE_LABELS.get(nxt, nxt.upper())
        console.print(f"\nNext: [bold]sdd round {nxt}[/bold] ({nxt_label})")
    else:
        console.print("\nAll rounds complete! Next: [bold]sdd compile[/bold]")


@app.command()
def status() -> None:
    """Show current session status."""
    session_dir, state = _load()
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(state)
    phases = list(ROUND_PHASES.keys())

    # Session info
    current_label = ""
    if state.current_round:
        cp = state.current_round.split("_", 1)[1]
        current_label = f"{state.current_round} — {PHASE_LABELS.get(cp, cp)}"

    info_table = Table(title=f"SDD Session: {session_dir.name}", show_lines=True)
    info_table.add_column("Property", style="cyan")
    info_table.add_column("Value")
    info_table.add_row("Current Round", current_label or "(none)")
    info_table.add_row(
        "Rounds Completed",
        ", ".join(state.rounds_completed) or "(none)",
    )
    agents_str = ", ".join(f"{identity[aid]}({aid})" for aid in agent_ids)
    info_table.add_row("Agents", agents_str)
    console.print(info_table)

    # Progress overview
    console.print("\n[bold]Round progress:[/bold]")
    for phase in phases:
        info = ROUND_PHASES[phase]
        round_key = f"r{info['round']}_{phase}"
        label = PHASE_LABELS.get(phase, phase.upper())
        if round_key in state.rounds_completed:
            icon = "[green]done[/green]"
        elif state.current_round == round_key:
            icon = "[yellow]in progress[/yellow]"
        else:
            icon = "[dim]pending[/dim]"
        console.print(f"  R{info['round']} {label}: {icon}")

    compiled = (session_dir / "compiled_report.md").exists()
    console.print(
        f"  COMPILE: {'[green]done[/green]' if compiled else '[dim]pending[/dim]'}"
    )

    # Output status for current round
    if state.current_round:
        phase = state.current_round.split("_", 1)[1]
        info = ROUND_PHASES.get(phase)
        if info:
            console.print(f"\n[bold]Outputs for {PHASE_LABELS.get(phase, phase)}:[/bold]")
            for aid in agent_ids:
                output = session_dir / aid / info["output"]
                if output.exists() and output.stat().st_size > 0:
                    size = output.stat().st_size
                    icon = f"[green]done[/green] ({size:,} bytes)"
                else:
                    icon = "[red]missing[/red]"
                console.print(f"  {aid} ({identity[aid]}): {icon}")


@app.command(name="compile")
def compile_cmd(
    timeout: int = typer.Option(600, help="Timeout for compilation in seconds"),
) -> None:
    """Run the final compilation (automated Claude call)."""
    session_dir, state = _load()

    console.print("Compiling final report...")
    report = compile_report(session_dir, state, timeout)
    console.print(
        Panel(
            f"[bold]Report written:[/bold]\n"
            f"  Markdown: {report}\n"
            f"  HTML: {report.with_suffix('.html')}",
            style="green",
        )
    )
    console.print("\nView with: [bold]sdd report[/bold]")


@app.command(name="next")
def next_cmd() -> None:
    """Advance one step: write prompts, or collect outputs."""
    session_dir, state = _load()

    if not state.current_round:
        console.print("Starting with [bold]QUESTIONS[/bold] round...")
        generate_prompts(session_dir, state, "questions")
        console.print("Prompts written. Next: [bold]sdd run[/bold], then [bold]sdd collect[/bold]")
        return

    phase = state.current_round.split("_", 1)[1]
    label = PHASE_LABELS.get(phase, phase.upper())

    if state.current_round in state.rounds_completed:
        nxt = next_phase(state)
        if nxt:
            nxt_label = PHASE_LABELS.get(nxt, nxt.upper())
            console.print(f"Advancing to [bold]{nxt_label}[/bold]...")
            generate_prompts(session_dir, state, nxt)
            console.print("Prompts written. Next: [bold]sdd run[/bold], then [bold]sdd collect[/bold]")
        else:
            console.print("All rounds complete! Next: [bold]sdd compile[/bold]")
        return

    result = check_outputs(session_dir, state)
    if not result["complete"]:
        console.print(f"Round [bold]{label}[/bold] — some outputs missing:")
        identity = load_identity(session_dir)
        for m in result["missing"]:
            console.print(f"  [red]missing[/red]: {m} ({identity[m]})")
        console.print("\n[bold]sdd run[/bold] to launch agents, then [bold]sdd next[/bold] again.")
        return

    if phase == "questions":
        _interactive_qa(session_dir, state)

    collect_and_route(session_dir, state)
    console.print(Panel(f"Round [bold]{label}[/bold] collected", style="green"))

    nxt = next_phase(state)
    if nxt:
        nxt_label = PHASE_LABELS.get(nxt, nxt.upper())
        generate_prompts(session_dir, state, nxt)
        console.print(f"Advanced to [bold]{nxt_label}[/bold]. Prompts written.")
        console.print("Next: [bold]sdd run[/bold], then [bold]sdd next[/bold]")
    else:
        console.print("All rounds complete! Next: [bold]sdd compile[/bold]")


@app.command()
def go(
    folder: str = typer.Argument(..., help="Path to the project/task folder"),
    agents: str = typer.Option(
        "claude,codex,gemini", help="Comma-separated list of agents"
    ),
    timeout: int = typer.Option(600, help="Timeout per agent in seconds"),
    compile_timeout: int = typer.Option(600, help="Timeout for final compilation"),
) -> None:
    """Run the full SDD process from scratch: init + all rounds + compile."""
    agent_list = [a.strip().lower() for a in agents.split(",")]
    phases = list(ROUND_PHASES.keys())
    total_rounds = len(phases)
    t_total_start = time.monotonic()

    # --- Init ---
    console.print(
        Panel(
            "[bold]SDD — Specification Development Drive[/bold]\n"
            f"Task folder: {folder}\n"
            f"Agents: {', '.join(agent_list)}\n"
            f"Rounds: {total_rounds} + compile",
            style="blue",
        )
    )
    session_dir = create_session(folder, agent_list)
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(load_session(session_dir)[1])

    agent_summary = "  ".join(
        f"[cyan]{identity[aid]}[/cyan]({aid})" for aid in agent_ids
    )
    console.print(f"  Session: [bold]{session_dir.name}[/bold]")
    console.print(f"  Agents:  {agent_summary}")

    # --- Run all phases ---
    _run_remaining_phases(session_dir, phases, identity, agent_ids, timeout, total_rounds)

    # --- Compile ---
    _run_compile(session_dir, compile_timeout)

    total_elapsed = time.monotonic() - t_total_start
    console.print(
        Panel(
            f"[bold green]SDD Complete![/bold green]\n\n"
            f"  Total time: [bold]{_fmt_elapsed(total_elapsed)}[/bold]\n\n"
            f"  View: [bold]sdd report[/bold]",
            style="green",
        )
    )


@app.command()
def resume(
    timeout: int = typer.Option(600, help="Timeout per agent in seconds"),
    compile_timeout: int = typer.Option(600, help="Timeout for final compilation"),
) -> None:
    """Resume from where the session stopped — runs remaining rounds + compile."""
    session_dir, state = _load()
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(state)
    all_phases = list(ROUND_PHASES.keys())
    total_rounds = len(all_phases)
    t_total_start = time.monotonic()

    # Figure out which phases still need to run
    remaining: list[str] = []
    for phase in all_phases:
        info = ROUND_PHASES[phase]
        round_key = f"r{info['round']}_{phase}"
        if round_key not in state.rounds_completed:
            remaining.append(phase)

    if not remaining:
        # All rounds done — just need compile?
        if not (session_dir / "compiled_report.md").exists():
            console.print("All rounds complete. Running compile...")
            _run_compile(session_dir, compile_timeout)
        else:
            console.print("Session is fully complete. View with [bold]sdd report[/bold]")
        return

    completed = [p for p in all_phases if p not in remaining]
    console.print(
        Panel(
            f"[bold]SDD — Resuming[/bold]\n"
            f"Session: {session_dir.name}\n"
            f"Completed: {', '.join(PHASE_LABELS[p] for p in completed) or '(none)'}\n"
            f"Remaining: {', '.join(PHASE_LABELS[p] for p in remaining)}",
            style="blue",
        )
    )

    # --- Run remaining phases ---
    _run_remaining_phases(session_dir, remaining, identity, agent_ids, timeout, total_rounds)

    # --- Compile ---
    _run_compile(session_dir, compile_timeout)

    total_elapsed = time.monotonic() - t_total_start
    console.print(
        Panel(
            f"[bold green]SDD Complete![/bold green]\n\n"
            f"  Total time (this run): [bold]{_fmt_elapsed(total_elapsed)}[/bold]\n\n"
            f"  View: [bold]sdd report[/bold]",
            style="green",
        )
    )


@app.command()
def report() -> None:
    """Open the compiled report."""
    session_dir, _ = _load()

    html = session_dir / "compiled_report.html"
    md = session_dir / "compiled_report.md"

    if html.exists():
        webbrowser.open(html.as_uri())
        console.print(f"Opened: {html}")
    elif md.exists():
        console.print(md.read_text())
    else:
        console.print("[red]No compiled report found. Run 'sdd compile' first.[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# Shared orchestration logic (used by `go` and `resume`)
# ---------------------------------------------------------------------------


def _run_remaining_phases(
    session_dir: Path,
    phases: list[str],
    identity: dict,
    agent_ids: list[str],
    timeout: int,
    total_rounds: int,
) -> None:
    """Run a list of phases sequentially with live output."""
    for phase in phases:
        _run_phase(session_dir, phase, identity, agent_ids, timeout, total_rounds)


def _run_compile(session_dir: Path, compile_timeout: int) -> None:
    """Run the compile step."""
    if (session_dir / "compiled_report.md").exists():
        console.print("\n  [green]Compiled report already exists — skipping[/green]")
        return

    console.print()
    console.rule("[bold blue]Compiling Final Report[/bold blue]")
    console.print("  Running Claude to synthesize all specs + judgments...")
    t_compile = time.monotonic()

    _, state = load_session(session_dir)
    report_path = compile_report(session_dir, state, compile_timeout)

    compile_elapsed = time.monotonic() - t_compile
    console.print(
        f"  Compilation done in [bold]{_fmt_elapsed(compile_elapsed)}[/bold]"
    )
    console.print(f"  Markdown: {report_path}")
    console.print(f"  HTML:     {report_path.with_suffix('.html')}")


# ---------------------------------------------------------------------------
# Interactive Q&A (Round 0)
# ---------------------------------------------------------------------------


def _interactive_qa(session_dir: Path, state) -> None:
    """Present each agent's questions and collect user answers."""
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(state)

    console.print(
        Panel(
            "Answer each agent's clarifying questions.\n"
            "Type your answer, then press [bold]Enter twice[/bold] (empty line) to finish.",
            title="Q&A Round",
            style="cyan",
        )
    )

    for aid in agent_ids:
        name = identity[aid].capitalize()
        output = session_dir / aid / "r0_questions_output.md"

        if not output.exists():
            console.print(f"[red]Missing:[/red] {aid}/{output.name}")
            raise typer.Exit(1)

        questions = output.read_text()
        console.print(Panel(questions, title=f"{name}'s Questions ({aid})", style="yellow"))

        console.print("[dim]Your answer (empty line to finish):[/dim]")
        answer = _read_multiline()

        if not answer.strip():
            answer = "(No additional context provided.)"

        write_answers(session_dir, aid, answer)
        console.print(f"  [green]Saved[/green] answers for {aid}\n")


def _read_multiline() -> str:
    """Read multi-line input until double empty-line or EOF."""
    lines: list[str] = []
    empty_count = 0
    try:
        while True:
            line = input()
            if not line:
                empty_count += 1
                if empty_count >= 2:
                    break
                lines.append("")
            else:
                empty_count = 0
                lines.append(line)
    except EOFError:
        pass
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    app()


if __name__ == "__main__":
    main()
