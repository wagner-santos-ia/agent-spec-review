"""Round logic: prompt generation, output collection, and file routing."""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from .anonymizer import scrub_all_references, scrub_self_references
from .session import SessionState, get_agent_ids, load_identity, save_session

TEMPLATE_DIR = Path(__file__).parent / "templates"

ROUND_PHASES: dict[str, dict] = {
    "questions": {
        "round": 0,
        "prompt": "r0_questions_prompt.md",
        "output": "r0_questions_output.md",
        "timeout": 300,   # 5 min — short task
    },
    "plan": {
        "round": 1,
        "prompt": "r1_plan_prompt.md",
        "output": "r1_plan_output.md",
        "timeout": 900,   # 15 min — writes full spec
    },
    "review": {
        "round": 2,
        "prompt": "r2_review_prompt.md",
        "output": "r2_review_output.md",
        "timeout": 600,   # 10 min — reads 2 specs + writes critique
    },
    "revise": {
        "round": 3,
        "prompt": "r3_revise_prompt.md",
        "output": "r3_revise_output.md",
        "timeout": 900,   # 15 min — rewrites full spec
    },
    "judge": {
        "round": 4,
        "prompt": "r4_judge_prompt.md",
        "output": "r4_judge_output.md",
        "timeout": 600,   # 10 min — reads 3 specs + ranks
    },
    "final": {
        "round": 5,
        "prompt": "r5_final_prompt.md",
        "output": "r5_final_output.md",
        "timeout": 900,   # 15 min — writes definitive spec
    },
}


def _get_env() -> Environment:
    return Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))


# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------


def generate_prompts(session_dir: Path, state: SessionState, phase: str) -> None:
    """Write prompt files for *phase* into each agent folder."""
    if phase not in ROUND_PHASES:
        raise ValueError(f"Unknown phase: {phase}")

    env = _get_env()
    template = env.get_template(f"r{ROUND_PHASES[phase]['round']}_{phase}.md.j2")
    info = ROUND_PHASES[phase]
    agent_ids = get_agent_ids(state)

    for aid in agent_ids:
        content = template.render(agent_id=aid, session_dir=str(session_dir))
        (session_dir / aid / info["prompt"]).write_text(content)

    state.current_round = f"r{info['round']}_{phase}"
    save_session(session_dir, state)


# ---------------------------------------------------------------------------
# Output collection & routing
# ---------------------------------------------------------------------------


def check_outputs(session_dir: Path, state: SessionState) -> dict:
    """Return which agents have/haven't written their output for the current round."""
    phase = _current_phase(state)
    info = ROUND_PHASES[phase]
    agent_ids = get_agent_ids(state)

    collected, missing = [], []
    for aid in agent_ids:
        output = session_dir / aid / info["output"]
        if output.exists() and output.stat().st_size > 0:
            collected.append(aid)
        else:
            missing.append(aid)

    return {"collected": collected, "missing": missing, "complete": len(missing) == 0}


def collect_and_route(session_dir: Path, state: SessionState) -> None:
    """Collect outputs for the current round and route files for the next."""
    phase = _current_phase(state)
    identity = load_identity(session_dir)

    router = {
        "questions": _route_questions,
        "plan": _route_plan,
        "review": _route_review,
        "revise": _route_revise,
        "judge": _route_judge,
        "final": _route_final,
    }

    router[phase](session_dir, state, identity)

    # Update state
    agent_ids = get_agent_ids(state)
    state.outputs_collected[state.current_round] = agent_ids
    state.rounds_completed.append(state.current_round)
    save_session(session_dir, state)


# ---------------------------------------------------------------------------
# Per-round routers
# ---------------------------------------------------------------------------


def _route_questions(
    session_dir: Path, state: SessionState, identity: dict
) -> None:
    """No-op — answers are written interactively by the CLI."""


def _route_plan(
    session_dir: Path, state: SessionState, identity: dict
) -> None:
    """Distribute anonymised plans to other agents for review."""
    agent_ids = get_agent_ids(state)
    plans: dict[str, str] = {}

    for aid in agent_ids:
        raw = (session_dir / aid / "r1_plan_output.md").read_text()
        plans[aid] = scrub_self_references(raw, identity[aid])

    # For each agent, place the OTHER two plans as plan_a / plan_b.
    distribution: dict[str, dict[str, str]] = {}
    for aid in agent_ids:
        others = [x for x in agent_ids if x != aid]
        distribution[aid] = {"plan_a": others[0], "plan_b": others[1]}
        (session_dir / aid / "r2_plan_a.md").write_text(plans[others[0]])
        (session_dir / aid / "r2_plan_b.md").write_text(plans[others[1]])

    # Persist mapping so review-routing knows which label maps to whom.
    _write_routing(session_dir, "plan_distribution.json", distribution)


def _route_review(
    session_dir: Path, state: SessionState, identity: dict
) -> None:
    """Route reviews back to the original plan authors."""
    agent_ids = get_agent_ids(state)
    distribution = _load_routing(session_dir, "plan_distribution.json")

    for target_id in agent_ids:
        reviewer_num = 1
        for reviewer_id in agent_ids:
            if reviewer_id == target_id:
                continue

            # In the reviewer's folder, what label was the target's plan?
            dist = distribution[reviewer_id]
            if dist["plan_a"] == target_id:
                label = "Plan A"
            elif dist["plan_b"] == target_id:
                label = "Plan B"
            else:
                continue

            review_text = (
                session_dir / reviewer_id / "r2_review_output.md"
            ).read_text()
            review_text = scrub_all_references(review_text)

            header = (
                f"# Review from Reviewer {reviewer_num}\n\n"
                f'**Note:** Your specification was labeled as "{label}" '
                f"in this review.\n\n---\n\n"
            )
            (session_dir / target_id / f"r3_reviewer_{reviewer_num}.md").write_text(
                header + review_text
            )
            reviewer_num += 1


def _route_revise(
    session_dir: Path, state: SessionState, identity: dict
) -> None:
    """Distribute all 3 revised specs (anonymised) for judging."""
    agent_ids = get_agent_ids(state)

    # Randomise label assignment
    labels = ["a", "b", "c"]
    shuffled = agent_ids.copy()
    random.shuffle(shuffled)
    label_map = dict(zip(shuffled, labels))

    _write_routing(session_dir, "revised_spec_labels.json", label_map)

    # Read & scrub
    revised: dict[str, str] = {}
    for aid in agent_ids:
        raw = (session_dir / aid / "r3_revise_output.md").read_text()
        revised[aid] = scrub_self_references(raw, identity[aid])

    # Write all 3 specs into every agent folder
    for target_id in agent_ids:
        for aid, label in label_map.items():
            (session_dir / target_id / f"r4_revised_spec_{label}.md").write_text(
                revised[aid]
            )


def _route_judge(
    session_dir: Path, state: SessionState, identity: dict
) -> None:
    """Compile judgments & reveal identities for the final round."""
    agent_ids = get_agent_ids(state)
    label_map = _load_routing(session_dir, "revised_spec_labels.json")
    label_to_agent = {v: k for k, v in label_map.items()}

    # --- all_revised_specs.md (with real names) ---
    spec_sections = []
    for label in ["a", "b", "c"]:
        aid = label_to_agent[label]
        name = identity[aid].capitalize()
        text = (session_dir / aid / "r3_revise_output.md").read_text()
        spec_sections.append(
            f"# {name}'s Revised Specification "
            f"(was Revised Spec {label.upper()})\n\n{text}"
        )
    all_specs = "\n\n---\n\n".join(spec_sections)

    # --- all_judgments.md (with real names) ---
    judgment_sections = []
    for aid in agent_ids:
        name = identity[aid].capitalize()
        text = (session_dir / aid / "r4_judge_output.md").read_text()
        judgment_sections.append(f"# {name}'s Judgment\n\n{text}")
    all_judgments = "\n\n---\n\n".join(judgment_sections)

    # Write into every agent folder
    for target_id in agent_ids:
        (session_dir / target_id / "r5_all_revised_specs.md").write_text(all_specs)
        (session_dir / target_id / "r5_all_judgments.md").write_text(all_judgments)


def _route_final(
    session_dir: Path, state: SessionState, identity: dict
) -> None:
    """Nothing to route — ready for compilation."""


# ---------------------------------------------------------------------------
# Answers (Round 0 — called from CLI after interactive Q&A)
# ---------------------------------------------------------------------------


def write_answers(
    session_dir: Path, agent_id: str, answer_text: str
) -> None:
    """Write the user's answers into an agent's folder."""
    path = session_dir / agent_id / "r0_answers.md"
    path.write_text(f"# Answers to Your Questions\n\n{answer_text}\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _current_phase(state: SessionState) -> str:
    if not state.current_round:
        raise RuntimeError("No round in progress. Run 'sdd round <phase>' first.")
    return state.current_round.split("_", 1)[1]


def _write_routing(session_dir: Path, filename: str, data: dict) -> None:
    (session_dir / filename).write_text(json.dumps(data, indent=2) + "\n")


def _load_routing(session_dir: Path, filename: str) -> dict:
    path = session_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Routing file not found: {path}")
    return json.loads(path.read_text())
