"""Parallel subprocess execution of AI coding agents with live progress and logging."""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable

from .session import SessionState, get_agent_ids, load_identity

# Command templates per agent.
# Key fix: Claude reads the prompt FILE directly (not a summary passed via -p),
# so it sees "Write to r0_questions_output.md in this directory" in context.
AGENT_COMMANDS: dict[str, str] = {
    "claude": (
        'cd "{agent_dir}" && claude -p '
        '"You are working in this directory: {agent_dir}\n'
        'Read the file {prompt_file} in this directory and follow ALL instructions in it exactly. '
        'Any files it tells you to write must be written in this directory." '
        '--allowedTools "Read,Write,Glob"'
    ),
    "codex": (
        'codex exec -C "{agent_dir}" --full-auto '
        '"Read {prompt_file} and follow all instructions."'
    ),
    "gemini": (
        'cd "{agent_dir}" && gemini -p '
        '"Read {prompt_file} and follow all instructions." '
        "--approval-mode yolo"
    ),
}


def _write_log(
    log_dir: Path,
    agent_id: str,
    agent_name: str,
    phase: str,
    cmd: str,
    result: dict,
) -> Path:
    """Write a detailed log file for one agent invocation."""
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")
    log_file = log_dir / f"{agent_id}_{agent_name}_{phase}_{timestamp}.log"

    lines = [
        f"Agent:     {agent_name} ({agent_id})",
        f"Phase:     {phase}",
        f"Timestamp: {datetime.now().isoformat()}",
        f"Command:   {cmd}",
        f"Elapsed:   {result.get('elapsed', 0):.1f}s",
        f"Success:   {result.get('success', False)}",
        f"Exit code: {result.get('returncode', 'N/A')}",
        "",
        "=== STDOUT (last 2000 chars) ===",
        result.get("stdout", "(empty)") or "(empty)",
        "",
        "=== STDERR (last 2000 chars) ===",
        result.get("stderr", "(empty)") or "(empty)",
        "",
    ]
    if "error" in result:
        lines.extend(["=== ERROR ===", result["error"], ""])

    log_file.write_text("\n".join(lines))
    return log_file


def run_agent(
    agent_name: str,
    agent_dir: Path,
    prompt_file: str,
    timeout: int = 600,
    on_start: Callable | None = None,
    on_finish: Callable | None = None,
    log_dir: Path | None = None,
    agent_id: str = "",
    phase: str = "",
    expected_output: str = "",
) -> dict:
    """Run a single agent subprocess and return the result."""
    template = AGENT_COMMANDS.get(agent_name.lower())
    if template is None:
        return {
            "agent": agent_name,
            "success": False,
            "elapsed": 0.0,
            "error": f"Unknown agent: {agent_name}. "
            f"Supported: {', '.join(AGENT_COMMANDS)}",
        }

    cmd = template.format(agent_dir=agent_dir, prompt_file=prompt_file)

    if on_start:
        on_start(agent_name)

    t0 = time.monotonic()
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.monotonic() - t0
        out = {
            "agent": agent_name,
            "success": result.returncode == 0,
            "elapsed": elapsed,
            "stdout": result.stdout[-2000:] if result.stdout else "",
            "stderr": result.stderr[-2000:] if result.stderr else "",
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        # Check if the agent wrote the output before the timeout killed it.
        # This is common — the agent finishes writing but the CLI process
        # hasn't exited yet (cleanup, token counting, etc.).
        output_path = agent_dir / expected_output if expected_output else None
        wrote_output = (
            output_path is not None
            and output_path.exists()
            and output_path.stat().st_size > 0
        )
        out = {
            "agent": agent_name,
            "success": wrote_output,
            "elapsed": elapsed,
            "error": "" if wrote_output else f"Timeout after {timeout}s",
            "stdout": "",
            "stderr": f"(timed out after {timeout}s but output file exists)"
            if wrote_output
            else "",
            "timeout_recovered": wrote_output,
        }
    except FileNotFoundError:
        elapsed = time.monotonic() - t0
        out = {
            "agent": agent_name,
            "success": False,
            "elapsed": elapsed,
            "error": f"Command not found — is '{agent_name}' installed?",
            "stdout": "",
            "stderr": "",
        }

    # Write log file
    if log_dir:
        log_path = _write_log(log_dir, agent_id, agent_name, phase, cmd, out)
        out["log_file"] = str(log_path)

    if on_finish:
        on_finish(out)
    return out


def run_all_agents(
    session_dir: Path,
    state: SessionState,
    prompt_filename: str,
    timeout: int = 600,
    on_start: Callable | None = None,
    on_finish: Callable | None = None,
    phase: str = "",
    expected_output: str = "",
) -> list[dict]:
    """Run all agents in parallel and return a list of results."""
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(state)
    log_dir = session_dir / "logs"
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=len(agent_ids)) as pool:
        futures = {}
        for aid in agent_ids:
            agent_name = identity[aid]
            agent_dir = session_dir / aid
            future = pool.submit(
                run_agent,
                agent_name,
                agent_dir,
                prompt_filename,
                timeout,
                on_start,
                on_finish,
                log_dir,
                aid,
                phase,
                expected_output,
            )
            futures[future] = aid

        for future in as_completed(futures):
            result = future.result()
            result["agent_id"] = futures[future]
            results.append(result)

    # Sort by agent_id for deterministic output
    results.sort(key=lambda r: r["agent_id"])
    return results
