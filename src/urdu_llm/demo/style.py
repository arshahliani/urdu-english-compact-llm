"""CSS for the chat demo."""

# Each message picks its direction from its own first strong letter,
# so Urdu reads right-to-left and English left-to-right.
DIRECTION_CSS = """
.message * { unicode-bidi: plaintext; text-align: start; }
textarea { unicode-bidi: plaintext; text-align: start; }
"""


# Nastaliq-friendly fonts with more line height, so Urdu letters do not clip.
FONT_CSS = """
.message, textarea {
  font-family: "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Segoe UI", sans-serif;
  line-height: 2;
}
"""

# Centre the page and limit its width on large screens.
LAYOUT_CSS = """
.gradio-container { max-width: 960px !important; margin: 0 auto !important; }
"""


def style_tag() -> str:
    return f"<style>{DIRECTION_CSS}{FONT_CSS}{LAYOUT_CSS}</style>"
