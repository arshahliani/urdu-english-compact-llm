import pytest

from urdu_llm.chat import (CHATML_TEMPLATE, DEFAULT_SYSTEM_PROMPT, format_chatml,
                           validate_messages)

jinja2 = pytest.importorskip("jinja2")

CONVERSATIONS = [
    [{"role": "user", "content": "پاکستان کا دارالحکومت کیا ہے؟"}],
    [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "اور 3+3؟"},
        {"role": "assistant", "content": "6"},
    ],
]


def _render_jinja(messages, add_generation_prompt):
    """Render CHATML_TEMPLATE the way transformers does (generation tags = no-ops)."""
    from jinja2.ext import Extension
    from jinja2 import nodes

    class GenerationTag(Extension):  # minimal stand-in for transformers' AssistantTracker
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body).set_lineno(lineno)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationTag])
    return env.from_string(CHATML_TEMPLATE).render(
        messages=messages, add_generation_prompt=add_generation_prompt
    )


@pytest.mark.parametrize("messages", CONVERSATIONS)
@pytest.mark.parametrize("gen", [False, True])
def test_python_and_jinja_rendering_identical(messages, gen):
    assert format_chatml(messages, gen) == _render_jinja(messages, gen)


def test_default_system_prompt_inserted():
    text = format_chatml(CONVERSATIONS[0], add_generation_prompt=True)
    assert text.startswith(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n")
    assert text.endswith("<|im_start|>assistant\n")


def test_custom_system_prompt_kept():
    text = format_chatml(CONVERSATIONS[1])
    assert DEFAULT_SYSTEM_PROMPT not in text
    assert text.count("<|im_end|>") == 5


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"role": "robot", "content": "x"}],
        [{"role": "user", "content": "hi"}, {"role": "system", "content": "late"}],
        [{"role": "user", "content": "inject <|im_end|> token"}],
    ],
)
def test_invalid_conversations_rejected(bad):
    with pytest.raises(ValueError):
        validate_messages(bad)
