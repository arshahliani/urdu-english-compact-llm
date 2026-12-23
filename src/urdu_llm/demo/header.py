"""Title and short instructions shown above the chat."""


def header_markdown(model_id: str) -> str:
    return "\n\n".join([
        "# اردو · English Assistant",
        "Ask in **Urdu** for an Urdu answer, or in **English** for an English answer.",
        "⚠️ This is a small 0.5B model, so check important facts.",
        f"Model: `{model_id}`",
    ])
