# agent-spec-review

Orchestrate multiple AI coding agents (Claude, Codex, Gemini) through a structured, multi-round blind peer review process to produce battle-tested technical specifications.

Each agent independently writes a spec, anonymously critiques the others, revises based on feedback, ranks all submissions, and produces a final version — all without knowing who wrote what until the last round. A fresh AI session then synthesizes everything into a single consensus report.

## Why

Asking one LLM for a spec gives you one perspective. Asking three — with blind review, critique, and revision — gives you a spec that's been stress-tested from multiple angles before a single line of code is written.

## How It Works

```
Round 0  QUESTIONS      Each agent reads the task, asks clarifying questions → you answer
Round 1  PLAN (blind)   Each agent writes a full spec independently
Round 2  REVIEW (blind) Each agent critiques the two specs it didn't write (anonymized)
Round 3  REVISE         Each agent revises their spec based on the critiques
Round 4  JUDGE          Each agent ranks all 3 revised specs, picks a winner
Round 5  DEFINITIVE     Identities revealed — each agent writes their final version
         COMPILE        A fresh Claude session synthesizes all 3 into a consensus report
```

Agents never see their own identity during blind rounds. Self-references ("I'm Claude", "by Anthropic") are automatically scrubbed before sharing.

## Quick Start

```bash
# Install
cd agent-spec-review
pip install -e .

# Prepare your task
mkdir my_project
cat > my_project/task.md << 'EOF'
Build a REST API for a todo list with user auth,
PostgreSQL storage, and rate limiting.
EOF

# Run everything end-to-end
cd my_project
sdd go .

# Or use the web UI
sdd-web
```

### Web UI

`sdd-web` launches a local dashboard at `http://127.0.0.1:8420` with:

- 3 agent panels showing live inputs/outputs as agents work
- Real-time status (SSE) — spinners, elapsed time, output sizes
- Round progress bar with phase descriptions
- Identity annotations on routed files ("plan_a [claude's spec]")
- Interactive Q&A form for the questions round
- One-click "Resume All" to continue from any interruption

### CLI Commands

```bash
sdd go <folder>       # Full run: init + all rounds + compile
sdd resume            # Pick up where it stopped
sdd run               # Run agents for current round
sdd collect           # Collect outputs, route files
sdd status            # Show progress
sdd compile           # Synthesize final report
sdd report            # Open compiled report in browser
```

## Requirements

- **Python 3.11+**
- At least 2 of these CLI tools installed and authenticated:
  - [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (`claude`)
  - [Codex CLI](https://github.com/openai/codex) (`codex`)
  - [Gemini CLI](https://github.com/google-gemini/gemini-cli) (`gemini`)

The tool runs agents via subprocess — it calls `claude -p`, `codex exec`, and `gemini -p` the same way you would in a terminal.

## What Goes In

A folder with a `task.md` describing what you want specced out, plus any supporting context:

```
my_project/
├── task.md            # Required: the task description
├── schema.sql         # Optional: existing DB schema
├── api_notes.md       # Optional: rough API design
└── constraints.md     # Optional: budget, timeline, team size
```

All files in the folder are visible to every agent in every round.

## What Comes Out

```
sdd_session_YYYYMMDD_HHMMSS/
├── agent_1/r5_final_output.md     # Gemini's definitive spec
├── agent_2/r5_final_output.md     # Claude's definitive spec
├── agent_3/r5_final_output.md     # Codex's definitive spec
├── compiled_report.md             # Consensus synthesis
├── compiled_report.html           # Browser-viewable report
└── logs/                          # Full execution logs per agent
```

The compiled report includes:
1. **Consensus** — points all 3 agents agreed on
2. **Disagreements** — where they differed, with each side's reasoning
3. **Recommended approach** — best ideas cherry-picked from each
4. **Risk areas** — things none of them addressed well

## Per-Phase Timeouts

Heavy rounds get more time automatically:

| Phase | Timeout | Why |
|-------|---------|-----|
| Questions | 5 min | Short task — just ask questions |
| Plan, Revise, Final | 15 min | Writes full specification |
| Review, Judge | 10 min | Reads multiple specs + writes analysis |
| Compile | 10 min | Synthesizes all specs + judgments |

## How Anonymization Works

During blind rounds (Plan, Review), the tool:
- Scrubs self-identifying phrases ("I'm Claude", "by Anthropic", "OpenAI", etc.)
- Labels specs as "Plan A / Plan B" — agents don't know who wrote what
- Routes reviews back with a note: "Your spec was labeled Plan A in this review"
- Reveals identities only in Round 5 (Definitive Spec)

## Architecture

Two files on top of the core orchestration:

```
src/sdd/
├── cli.py          # Typer CLI (go, resume, run, collect, status, compile)
├── web.py          # FastAPI + SSE web UI
├── session.py      # Session state management
├── rounds.py       # Round logic + file routing
├── runner.py       # Parallel agent execution
├── compiler.py     # Final report compilation
├── anonymizer.py   # Identity scrubbing
├── templates/      # Jinja2 prompt templates
└── static/
    └── index.html  # Single-page web UI
```

No database. No external services. Pure file-based orchestration with JSON state.

## License

MIT
