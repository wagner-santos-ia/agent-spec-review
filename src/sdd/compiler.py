"""Final report compilation via claude -p."""

from __future__ import annotations

import subprocess
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from .session import SessionState, get_agent_ids, load_identity

TEMPLATE_DIR = Path(__file__).parent / "templates"


def compile_report(
    session_dir: Path, state: SessionState, timeout: int = 600
) -> Path:
    """Assemble all final specs + judgments, run claude -p, write report."""
    identity = load_identity(session_dir)
    agent_ids = get_agent_ids(state)

    materials = _assemble_materials(session_dir, agent_ids, identity)

    # Render compile prompt via template
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))
    template = env.get_template("compile.md.j2")
    compile_prompt = template.render(materials=materials)

    # Write prompt to file (avoids shell argument-length limits)
    prompt_path = session_dir / "compile_prompt.md"
    prompt_path.write_text(compile_prompt)

    # Run a fresh Claude session to compile
    result = subprocess.run(
        [
            "claude",
            "-p",
            "Read compile_prompt.md and follow all instructions. "
            "Write the compilation report to compiled_report.md in this directory.",
            "--allowedTools",
            "Read,Write",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(session_dir),
    )

    report_path = session_dir / "compiled_report.md"
    if not report_path.exists():
        # Fall back: maybe Claude printed the report to stdout instead
        if result.stdout.strip():
            report_path.write_text(result.stdout)
        else:
            raise RuntimeError(
                f"Compilation failed — compiled_report.md was not created.\n"
                f"stderr: {result.stderr[-500:]}"
            )

    # Generate HTML wrapper
    _generate_html(session_dir, identity)

    return report_path


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _assemble_materials(
    session_dir: Path, agent_ids: list[str], identity: dict
) -> str:
    """Combine final specs + judgments into a single string."""
    sections: list[str] = []

    for aid in agent_ids:
        name = identity[aid].capitalize()
        agent_dir = session_dir / aid

        final = agent_dir / "r5_final_output.md"
        if final.exists():
            sections.append(f"# {name}'s Final Specification\n\n{final.read_text()}")

    for aid in agent_ids:
        name = identity[aid].capitalize()
        agent_dir = session_dir / aid

        judgment = agent_dir / "r4_judge_output.md"
        if judgment.exists():
            sections.append(f"# {name}'s Judgment\n\n{judgment.read_text()}")

    return "\n\n---\n\n".join(sections)


def _generate_html(session_dir: Path, identity: dict) -> None:
    """Wrap compiled_report.md in a minimal HTML page."""
    md_path = session_dir / "compiled_report.md"
    if not md_path.exists():
        return

    content = md_path.read_text()

    identity_rows = "\n".join(
        f"        <tr><td>{k}</td><td>{v}</td></tr>"
        for k, v in identity.items()
        if k.startswith("agent_")
    )

    # Escape HTML entities in the markdown content
    escaped = (
        content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>SDD Compiled Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 900px; margin: 40px auto; padding: 0 20px;
      line-height: 1.6; color: #1a1a1a;
    }}
    pre {{
      background: #f5f5f5; padding: 16px; border-radius: 8px;
      overflow-x: auto; white-space: pre-wrap; word-wrap: break-word;
    }}
    h1 {{ border-bottom: 2px solid #333; padding-bottom: 8px; }}
    .toggle {{
      cursor: pointer; background: #007aff; color: #fff; border: none;
      padding: 8px 16px; border-radius: 6px; margin: 20px 0; font-size: 14px;
    }}
    .toggle:hover {{ background: #005ecb; }}
    .id-table {{ display: none; border-collapse: collapse; margin: 10px 0; }}
    .id-table td, .id-table th {{
      border: 1px solid #ddd; padding: 8px 12px; text-align: left;
    }}
    .id-table th {{ background: #f0f0f0; }}
  </style>
</head>
<body>
  <h1>SDD Compiled Report</h1>
  <button class="toggle" onclick="
    var t = document.getElementById('idmap');
    t.style.display = t.style.display === 'none' ? 'table' : 'none';
  ">Toggle Identity Map</button>
  <table id="idmap" class="id-table">
    <tr><th>Agent ID</th><th>Tool</th></tr>
{identity_rows}
  </table>
  <pre>{escaped}</pre>
</body>
</html>
"""
    (session_dir / "compiled_report.html").write_text(html)
