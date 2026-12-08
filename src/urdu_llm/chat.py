"""ChatML chat template shared by SFT, evaluation and the demo.

Qwen2.5 uses ChatML:

    <|im_start|>system
    ...<|im_end|>
    <|im_start|>user
    ...<|im_end|>
    <|im_start|>assistant
    ...<|im_end|>

We install ONE explicit template on every tokenizer we train or evaluate
(base, CPT and SFT models) so that training and inference format text
identically. Differences from Qwen's stock template:

* the default system prompt is our bilingual instruction instead of
  "You are Qwen, created by Alibaba Cloud ...";
* assistant turns are wrapped in ``{% generation %}`` markers, so
  ``apply_chat_template(..., return_assistant_tokens_mask=True)`` (used for
  assistant-only loss in TRL) knows which tokens to train on. ``<|im_end|>``
  is inside the mask: the model must learn to stop.
"""
from __future__ import annotations

from typing import Iterable, Mapping

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS_TOKEN = IM_END  # generation stops here for chat models
PAD_TOKEN = "<|endoftext|>"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant. Reply in Urdu when the user writes in Urdu "
    "and in English when the user writes in English, unless the user asks for a specific language."
)
SYSTEM_PROMPT_UR = (
    "آپ ایک مددگار دو لسانی معاون ہیں۔ صارف اردو میں لکھے تو اردو میں جواب دیں "
    "اور انگریزی میں لکھے تو انگریزی میں۔"
)

ROLES = ("system", "user", "assistant")

if "'" in DEFAULT_SYSTEM_PROMPT:  # it is embedded in a single-quoted Jinja literal
    raise ValueError("DEFAULT_SYSTEM_PROMPT must not contain single quotes")

CHATML_TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' -%}"
    "{{- '<|im_start|>system\\n" + DEFAULT_SYSTEM_PROMPT + "<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{% generation %}{{- message['content'] + '<|im_end|>' -}}{% endgeneration %}"
    "{{- '\\n' -}}"
    "{%- else -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
)


def validate_messages(messages: Iterable[Mapping[str, str]]) -> list[dict]:
    """Check roles / contents and return a plain list of {'role', 'content'} dicts."""
    out = []
    for i, msg in enumerate(messages):
        role, content = msg.get("role"), msg.get("content")
        if role not in ROLES:
            raise ValueError(f"message {i}: unknown role {role!r}")
        if role == "system" and i != 0:
            raise ValueError("a system message may only appear first")
        if not isinstance(content, str):
            raise ValueError(f"message {i}: content must be a string")
        if IM_START in content or IM_END in content:
            raise ValueError(f"message {i}: content contains a ChatML control token")
        out.append({"role": role, "content": content})
    if not out:
        raise ValueError("empty conversation")
    return out


def format_chatml(messages: Iterable[Mapping[str, str]], add_generation_prompt: bool = False) -> str:
    """Pure-Python rendering, byte-identical to ``CHATML_TEMPLATE`` (tested)."""
    msgs = validate_messages(messages)
    parts = []
    if msgs[0]["role"] != "system":
        parts.append(f"{IM_START}system\n{DEFAULT_SYSTEM_PROMPT}{IM_END}\n")
    for m in msgs:
        parts.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def apply_template_to_tokenizer(tokenizer) -> None:
    """Install our ChatML template and pad token on a Hugging Face tokenizer."""
    tokenizer.chat_template = CHATML_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = PAD_TOKEN
