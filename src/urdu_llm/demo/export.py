"""Save a conversation as a Markdown file."""
from __future__ import annotations

import tempfile

NAMES = {"user": "You", "assistant": "Assistant"}


def message_text(content) -> str:
    """Gradio gives either a string or a list of text parts."""
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content if isinstance(content, str) else ""


def to_markdown(history: list) -> str:
    lines = ["# Chat transcript", ""]
    for turn in history or []:
        if not isinstance(turn, dict) or turn.get("role") not in NAMES:
            continue
        text = message_text(turn.get("content")).strip()
        if text:
            lines += [f"**{NAMES[turn['role']]}:** {text}", ""]
    return "\n".join(lines)


def save_transcript(history: list) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".md", prefix="chat-",
                                     delete=False, encoding="utf-8") as f:
        f.write(to_markdown(history))
    return f.name
