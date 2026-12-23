"""CSS for the chat demo."""

# Each message picks its direction from its own first strong letter,
# so Urdu reads right-to-left and English left-to-right.
DIRECTION_CSS = """
.message * { unicode-bidi: plaintext; text-align: start; }
textarea { unicode-bidi: plaintext; text-align: start; }
"""


def style_tag() -> str:
    return f"<style>{DIRECTION_CSS}</style>"
