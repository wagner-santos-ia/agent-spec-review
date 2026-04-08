"""Self-reference scrubbing to keep agent identities hidden during blind rounds."""

from __future__ import annotations

import re

# Patterns that reveal which AI tool wrote the text.
# Each key maps to a list of compiled regexes.
_SCRUB_PATTERNS: dict[str, list[re.Pattern]] = {
    "claude": [
        re.compile(r"\bI(?:'m| am) Claude\b", re.I),
        re.compile(r"\bAs Claude\b", re.I),
        re.compile(r"\bClaude here\b", re.I),
        re.compile(r"\bby Anthropic\b", re.I),
        re.compile(r"\bAnthropic(?:'s)?\b", re.I),
        re.compile(r"\bClaude (?:3|3\.5|4|Opus|Sonnet|Haiku)\b", re.I),
        re.compile(
            r"\bas an AI (?:assistant )?(?:made |created |developed |built )?by Anthropic\b",
            re.I,
        ),
        re.compile(
            r"\bI was (?:made|created|developed|built|trained) by Anthropic\b", re.I
        ),
    ],
    "codex": [
        re.compile(r"\bI(?:'m| am) Codex\b", re.I),
        re.compile(r"\bAs Codex\b", re.I),
        re.compile(r"\bCodex here\b", re.I),
        re.compile(r"\bby OpenAI\b", re.I),
        re.compile(r"\bOpenAI(?:'s)?\b", re.I),
        re.compile(r"\bGPT-?\d\b", re.I),
        re.compile(r"\bChatGPT\b", re.I),
        re.compile(
            r"\bas an AI (?:assistant )?(?:made |created |developed |built )?by OpenAI\b",
            re.I,
        ),
        re.compile(
            r"\bI was (?:made|created|developed|built|trained) by OpenAI\b", re.I
        ),
    ],
    "gemini": [
        re.compile(r"\bI(?:'m| am) Gemini\b", re.I),
        re.compile(r"\bAs Gemini\b", re.I),
        re.compile(r"\bGemini here\b", re.I),
        re.compile(r"\bby Google\b", re.I),
        re.compile(r"\bGoogle(?:'s)? (?:AI|DeepMind)\b", re.I),
        re.compile(r"\bGoogle DeepMind\b", re.I),
        re.compile(r"\bBard\b", re.I),
        re.compile(
            r"\bas an AI (?:assistant )?(?:made |created |developed |built )?by Google\b",
            re.I,
        ),
        re.compile(
            r"\bI was (?:made|created|developed|built|trained) by Google\b", re.I
        ),
    ],
}

_REDACTED = "[REDACTED]"


def scrub_self_references(text: str, agent_name: str) -> str:
    """Remove phrases that reveal *this* agent's identity."""
    patterns = _SCRUB_PATTERNS.get(agent_name.lower(), [])
    for pat in patterns:
        text = pat.sub(_REDACTED, text)
    return text


def scrub_all_references(text: str) -> str:
    """Remove all agent-identifying phrases (used when sharing reviews)."""
    for patterns in _SCRUB_PATTERNS.values():
        for pat in patterns:
            text = pat.sub(_REDACTED, text)
    return text
