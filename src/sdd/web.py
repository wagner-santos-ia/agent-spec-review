"""SDD Web UI — FastAPI backend with SSE for real-time agent status."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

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

app = FastAPI(title="SDD Web UI")

STATIC_DIR = Path(__file__).parent / "static"

PHASE_LABELS = {
    "questions": "Questions",
    "plan": "Plan",
    "review": "Review",
    "revise": "Revise",
    "judge": "Judge",
    "final": "Definitive Spec",
}

# ---------------------------------------------------------------------------
# SSE event bus
# ---------------------------------------------------------------------------

_event_queues: list[asyncio.Queue] = []
_event_loop: asyncio.AbstractEventLoop | None = None
_running_phase: str | None = None  # Track what's currently running


def _broadcast(event: dict) -> None:
    """Push an event to all connected SSE clients (thread-safe)."""
    if _event_loop:
        for q in list(_event_queues):
            _event_loop.call_soon_threadsafe(q.put_nowait, event)


@app.on_event("startup")
async def _capture_loop() -> None:
    global _event_loop
    _event_loop = asyncio.get_running_loop()


@app.get("/api/events")
async def sse_events() -> StreamingResponse:
    queue: asyncio.Queue = asyncio.Queue()
    _event_queues.append(queue)

    async def stream():
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if queue in _event_queues:
                _event_queues.remove(queue)

    return StreamingResponse(stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(500, "index.html not found")
    return HTMLResponse(html_path.read_text())


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------


@app.get("/api/sessions")
async def list_sessions() -> list[dict]:
    sessions = sorted(Path.cwd().glob("sdd_session_*"), reverse=True)
    result = []
    for s in sessions:
        sj = s / "session.json"
        if sj.exists():
            data = json.loads(sj.read_text())
            result.append({
                "name": s.name,
                "created": data.get("created", ""),
                "current_round": data.get("current_round", ""),
                "rounds_completed": data.get("rounds_completed", []),
            })
    return result


@app.get("/api/session/{name}")
async def get_session(name: str) -> dict:
    session_dir = Path.cwd() / name
    if not (session_dir / "session.json").exists():
        raise HTTPException(404, f"Session not found: {name}")

    _, state = load_session(session_dir)
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(state)
    phases = list(ROUND_PHASES.keys())

    # Build per-agent file inventory
    agents_info = {}
    for aid in agent_ids:
        agent_dir = session_dir / aid
        files = {}
        for f in sorted(agent_dir.glob("*.md")):
            files[f.name] = f.stat().st_size
        agents_info[aid] = {
            "name": identity[aid],
            "files": files,
        }

    # Build round status
    rounds_status = {}
    for phase in phases:
        info = ROUND_PHASES[phase]
        round_key = f"r{info['round']}_{phase}"
        outputs = {}
        for aid in agent_ids:
            out = session_dir / aid / info["output"]
            outputs[aid] = {
                "exists": out.exists() and out.stat().st_size > 0,
                "size": out.stat().st_size if out.exists() else 0,
            }
        rounds_status[phase] = {
            "round_num": info["round"],
            "label": PHASE_LABELS.get(phase, phase),
            "completed": round_key in state.rounds_completed,
            "is_current": state.current_round == round_key,
            "prompt_file": info["prompt"],
            "output_file": info["output"],
            "outputs": outputs,
        }

    compiled = (session_dir / "compiled_report.md").exists()

    # Load routing metadata so the UI can annotate who wrote what
    routing = {}
    for fname in ["plan_distribution.json", "revised_spec_labels.json"]:
        fpath = session_dir / fname
        if fpath.exists():
            routing[fname.replace(".json", "")] = json.loads(fpath.read_text())

    # Build a human-readable file→identity map for the UI
    # e.g. {"r2_plan_a.md": "codex", "r3_reviewer_1.md": "from gemini", ...}
    file_annotations: dict[str, dict[str, str]] = {aid: {} for aid in agent_ids}
    id_map = {k: v for k, v in identity.items() if k.startswith("agent_")}

    # Annotate plan distribution files (r2_plan_a/b)
    plan_dist = routing.get("plan_distribution", {})
    for viewer_id, dist in plan_dist.items():
        if viewer_id not in file_annotations:
            continue
        for label, author_id in dist.items():  # plan_a → agent_X
            fname = f"r2_{label}.md"
            file_annotations[viewer_id][fname] = f"{id_map.get(author_id, '?')}'s spec"

    # Annotate reviewer files (r3_reviewer_1/2)
    for target_id in agent_ids:
        reviewer_num = 1
        for other_id in agent_ids:
            if other_id == target_id:
                continue
            fname = f"r3_reviewer_{reviewer_num}.md"
            file_annotations[target_id][fname] = f"review from {id_map.get(other_id, '?')}"
            reviewer_num += 1

    # Annotate revised spec files (r4_revised_spec_a/b/c)
    spec_labels = routing.get("revised_spec_labels", {})
    for author_id, label in spec_labels.items():
        fname = f"r4_revised_spec_{label}.md"
        for viewer_id in agent_ids:
            file_annotations[viewer_id][fname] = f"{id_map.get(author_id, '?')}'s revision"

    return {
        "name": name,
        "created": state.created,
        "task_folder": state.task_folder,
        "current_round": state.current_round,
        "agents": state.agents,
        "rounds_completed": state.rounds_completed,
        "agent_ids": agent_ids,
        "agents_info": agents_info,
        "rounds_status": rounds_status,
        "compiled": compiled,
        "running_phase": _running_phase,
        "identity": id_map,
        "file_annotations": file_annotations,
    }


@app.get("/api/session/{name}/agent/{agent_id}/file/{filename}")
async def get_agent_file(name: str, agent_id: str, filename: str) -> PlainTextResponse:
    path = Path.cwd() / name / agent_id / filename
    if not path.exists():
        raise HTTPException(404, f"File not found: {agent_id}/{filename}")
    return PlainTextResponse(path.read_text())


@app.get("/api/session/{name}/compiled")
async def get_compiled(name: str) -> PlainTextResponse:
    path = Path.cwd() / name / "compiled_report.md"
    if not path.exists():
        raise HTTPException(404, "Compiled report not found")
    return PlainTextResponse(path.read_text())


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


class CreateRequest(BaseModel):
    task_folder: str
    agents: str = "claude,codex,gemini"


@app.post("/api/session/create")
async def create(req: CreateRequest) -> dict:
    agent_list = [a.strip().lower() for a in req.agents.split(",")]
    session_dir = create_session(req.task_folder, agent_list)
    return {"name": session_dir.name, "session_dir": str(session_dir)}


class RunPhaseRequest(BaseModel):
    phase: str
    timeout: int = 600


@app.post("/api/session/{name}/run-phase")
async def run_phase(name: str, req: RunPhaseRequest) -> dict:
    global _running_phase
    if _running_phase:
        raise HTTPException(409, f"Already running phase: {_running_phase}")

    if req.phase not in ROUND_PHASES:
        raise HTTPException(400, f"Unknown phase: {req.phase}")

    session_dir = Path.cwd() / name
    if not (session_dir / "session.json").exists():
        raise HTTPException(404, f"Session not found: {name}")

    # Use per-phase timeout, fall back to request timeout
    phase_timeout = ROUND_PHASES[req.phase].get("timeout", req.timeout)
    _running_phase = req.phase
    thread = threading.Thread(
        target=_run_phase_thread,
        args=(session_dir, req.phase, phase_timeout),
        daemon=True,
    )
    thread.start()
    return {"status": "started", "phase": req.phase, "timeout": phase_timeout}


class AnswersRequest(BaseModel):
    answers: dict[str, str]  # {agent_id: answer_text}


@app.post("/api/session/{name}/answers")
async def submit_answers(name: str, req: AnswersRequest) -> dict:
    session_dir = Path.cwd() / name
    _, state = load_session(session_dir)
    for agent_id, answer_text in req.answers.items():
        write_answers(session_dir, agent_id, answer_text)
    return {"status": "ok", "saved": list(req.answers.keys())}


class ResumeRequest(BaseModel):
    timeout: int = 600
    compile_timeout: int = 600


@app.post("/api/session/{name}/resume")
async def resume_session(name: str, req: ResumeRequest) -> dict:
    global _running_phase
    if _running_phase:
        raise HTTPException(409, f"Already running phase: {_running_phase}")

    session_dir = Path.cwd() / name
    if not (session_dir / "session.json").exists():
        raise HTTPException(404, f"Session not found: {name}")

    _running_phase = "resume"
    thread = threading.Thread(
        target=_resume_thread,
        args=(session_dir, req.timeout, req.compile_timeout),
        daemon=True,
    )
    thread.start()
    return {"status": "started"}


@app.post("/api/session/{name}/compile")
async def compile_session(name: str) -> dict:
    global _running_phase
    if _running_phase:
        raise HTTPException(409, f"Already running: {_running_phase}")

    session_dir = Path.cwd() / name
    _running_phase = "compile"
    thread = threading.Thread(
        target=_compile_thread, args=(session_dir,), daemon=True
    )
    thread.start()
    return {"status": "started"}


# ---------------------------------------------------------------------------
# Background thread workers
# ---------------------------------------------------------------------------


def _run_phase_thread(session_dir: Path, phase: str, timeout: int) -> None:
    global _running_phase
    try:
        _, state = load_session(session_dir)
        info = ROUND_PHASES[phase]
        identity = load_identity(session_dir)
        agent_ids = get_agent_ids(state)

        _broadcast({"type": "phase_start", "phase": phase, "ts": time.time()})

        # Generate prompts if needed
        prompt_exists = (session_dir / agent_ids[0] / info["prompt"]).exists()
        if not prompt_exists:
            generate_prompts(session_dir, state, phase)
            _broadcast({"type": "prompts_written", "phase": phase})

        # Check if outputs already exist
        _, state = load_session(session_dir)
        existing = check_outputs(session_dir, state)

        if not existing["complete"]:
            # Run agents
            def on_start(agent_name: str) -> None:
                _broadcast({
                    "type": "agent_start",
                    "agent": agent_name,
                    "agent_id": _name_to_id(identity, agent_name),
                    "phase": phase,
                    "ts": time.time(),
                })

            def on_finish(result: dict) -> None:
                aid = _name_to_id(identity, result["agent"])
                out_file = session_dir / aid / info["output"]
                out_size = out_file.stat().st_size if out_file.exists() else 0
                _broadcast({
                    "type": "agent_finish",
                    "agent": result["agent"],
                    "agent_id": aid,
                    "phase": phase,
                    "success": result["success"],
                    "elapsed": round(result["elapsed"], 1),
                    "output_size": out_size,
                    "error": result.get("error", ""),
                    "timeout_recovered": result.get("timeout_recovered", False),
                    "ts": time.time(),
                })

            run_all_agents(
                session_dir, state, info["prompt"], timeout,
                on_start=on_start, on_finish=on_finish,
                phase=phase, expected_output=info["output"],
            )

        # Collect and route (skip questions — answers needed first)
        if phase != "questions":
            _, state = load_session(session_dir)
            round_key = f"r{info['round']}_{phase}"
            if round_key not in state.rounds_completed:
                collect_and_route(session_dir, state)

        _broadcast({"type": "phase_complete", "phase": phase, "ts": time.time()})
    except Exception as e:
        _broadcast({"type": "error", "phase": phase, "message": str(e)})
    finally:
        _running_phase = None


def _resume_thread(session_dir: Path, timeout: int, compile_timeout: int) -> None:
    global _running_phase
    try:
        all_phases = list(ROUND_PHASES.keys())

        for phase in all_phases:
            _, state = load_session(session_dir)
            info = ROUND_PHASES[phase]
            round_key = f"r{info['round']}_{phase}"
            if round_key in state.rounds_completed:
                continue

            _running_phase = phase

            # Skip questions if answers already exist
            if phase == "questions":
                agent_ids = get_agent_ids(state)
                answers_exist = all(
                    (session_dir / aid / "r0_answers.md").exists()
                    for aid in agent_ids
                )
                if not answers_exist:
                    # Run agents for questions, then wait for answers via UI
                    _run_phase_thread(session_dir, phase, timeout)
                    _broadcast({
                        "type": "waiting_answers",
                        "phase": "questions",
                        "ts": time.time(),
                    })
                    return  # Pause here — user submits answers, then calls resume again

                # Answers exist, just collect
                collect_and_route(session_dir, state)
                _broadcast({"type": "phase_complete", "phase": phase, "ts": time.time()})
                continue

            _run_phase_thread(session_dir, phase, timeout)

        # Compile
        _running_phase = "compile"
        if not (session_dir / "compiled_report.md").exists():
            _compile_thread(session_dir, compile_timeout)
        else:
            _broadcast({"type": "compile_complete", "ts": time.time()})

    except Exception as e:
        _broadcast({"type": "error", "message": str(e)})
    finally:
        _running_phase = None


def _compile_thread(session_dir: Path, timeout: int = 600) -> None:
    global _running_phase
    try:
        _broadcast({"type": "compile_start", "ts": time.time()})
        _, state = load_session(session_dir)
        compile_report(session_dir, state, timeout)
        _broadcast({"type": "compile_complete", "ts": time.time()})
    except Exception as e:
        _broadcast({"type": "error", "phase": "compile", "message": str(e)})
    finally:
        _running_phase = None


def _name_to_id(identity: dict, agent_name: str) -> str:
    for k, v in identity.items():
        if k.startswith("agent_") and v == agent_name:
            return k
    return ""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    import uvicorn
    import webbrowser

    port = 8420
    print(f"SDD Web UI starting at http://127.0.0.1:{port}")
    webbrowser.open(f"http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
