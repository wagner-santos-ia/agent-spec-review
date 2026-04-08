"""Session creation, state management, and identity mapping."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ROUND_ORDER = [
    "r0_questions",
    "r1_plan",
    "r2_review",
    "r3_revise",
    "r4_judge",
    "r5_final",
]

PHASE_NAMES = {
    "questions": "r0_questions",
    "plan": "r1_plan",
    "review": "r2_review",
    "revise": "r3_revise",
    "judge": "r4_judge",
    "final": "r5_final",
}


@dataclass
class SessionState:
    created: str
    task_folder: str
    session_dir: str
    current_round: str = ""
    agents: list[str] = field(default_factory=lambda: ["claude", "codex", "gemini"])
    rounds_completed: list[str] = field(default_factory=list)
    outputs_collected: dict[str, list[str]] = field(default_factory=dict)


def create_session(task_folder: str, agents: list[str] | None = None) -> Path:
    """Create a new SDD session from a task folder."""
    task_path = Path(task_folder).resolve()
    if not task_path.is_dir():
        raise FileNotFoundError(f"Task folder not found: {task_path}")

    agents = agents or ["claude", "codex", "gemini"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path.cwd() / f"sdd_session_{timestamp}"
    session_dir.mkdir(parents=True)

    # Copy task folder (read-only reference).
    # Exclude any sdd_session_* dirs to prevent recursive nesting when
    # the user runs `sdd go .` from a directory that already has sessions.
    def _ignore(directory: str, entries: list[str]) -> list[str]:
        return [e for e in entries if e.startswith("sdd_session_")]

    shutil.copytree(task_path, session_dir / "task", ignore=_ignore)

    # Create agent folders
    for i in range(len(agents)):
        (session_dir / f"agent_{i + 1}").mkdir()

    # Random identity assignment
    shuffled = agents.copy()
    random.shuffle(shuffled)
    identity = {f"agent_{i + 1}": name for i, name in enumerate(shuffled)}
    identity["assignment"] = "random"
    _write_json(session_dir / "identity.json", identity)

    # Session state
    state = SessionState(
        created=datetime.now().isoformat(),
        task_folder=str(task_path),
        session_dir=str(session_dir),
        agents=shuffled,
    )
    save_session(session_dir, state)

    # git init — required for Codex compatibility
    try:
        subprocess.run(
            ["git", "init"], cwd=session_dir, capture_output=True, check=False
        )
        subprocess.run(
            ["git", "add", "."], cwd=session_dir, capture_output=True, check=False
        )
        subprocess.run(
            ["git", "commit", "-m", "sdd init", "--allow-empty"],
            cwd=session_dir,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        pass  # git not installed — Codex won't work but Claude/Gemini will

    return session_dir


def save_session(session_dir: Path, state: SessionState) -> None:
    _write_json(session_dir / "session.json", asdict(state))


def load_session(session_dir: Path | None = None) -> tuple[Path, SessionState]:
    if session_dir is None:
        session_dir = find_session()
    session_dir = Path(session_dir)
    path = session_dir / "session.json"
    if not path.exists():
        raise FileNotFoundError(f"No session.json in {session_dir}")
    data = json.loads(path.read_text())
    return session_dir, SessionState(**data)


def find_session() -> Path:
    """Find the most recent SDD session in the current directory."""
    candidates = sorted(Path.cwd().glob("sdd_session_*"), reverse=True)
    if not candidates:
        raise FileNotFoundError(
            "No SDD session found in current directory. Run 'sdd init' first."
        )
    return candidates[0]


def load_identity(session_dir: Path) -> dict:
    return json.loads((session_dir / "identity.json").read_text())


def get_agent_ids(state: SessionState) -> list[str]:
    return [f"agent_{i + 1}" for i in range(len(state.agents))]


def next_phase(state: SessionState) -> str | None:
    """Return the next phase name after the current round, or None if done."""
    if not state.current_round:
        return "questions"
    phases = list(PHASE_NAMES.keys())
    current_phase = state.current_round.split("_", 1)[1]
    try:
        idx = phases.index(current_phase)
    except ValueError:
        return None
    if idx + 1 < len(phases):
        return phases[idx + 1]
    return None


# --- helpers ---

def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_routing_json(session_dir: Path, filename: str) -> dict:
    path = session_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Routing file not found: {path}")
    return json.loads(path.read_text())
