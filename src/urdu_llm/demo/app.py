"""Stage 5 - Gradio chat demo of the final bilingual model.

    python -m urdu_llm.demo.app                                   # final model from the Hub
    python -m urdu_llm.demo.app --model outputs/sft_from_cpt/calibrated/model --share

Runs on CPU (0.5 B parameters, ~2 GB RAM) or GPU. Answers stream token by token
and stop at ``<|im_end|>``. Ask in Urdu for an Urdu answer, in English for an
English one; the side-by-side tab compares the model with its Q2 baseline.
"""
from __future__ import annotations

import argparse
import os
from threading import Thread

from ..chat import DEFAULT_SYSTEM_PROMPT, apply_template_to_tokenizer
from .style import style_tag

DEFAULT_MODEL = os.environ.get("URDU_LLM_MODEL", "arehmanshahliani/urdu-english-qwen2.5-0.5b-sft")
STOP = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]
EXAMPLES = [
    "پاکستان کا قومی شاعر کون ہے؟",
    "مندرجہ ذیل جملے کا انگریزی میں ترجمہ کریں: آج موسم بہت خوشگوار ہے۔",
    "صحت مند رہنے کے تین طریقے بتائیں۔",
    "What is the capital of Pakistan?",
    "Translate into Urdu: Education is the key to progress.",
    "Explain photosynthesis in two sentences.",
]


class Chat:
    def __init__(self, model_id: str, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        apply_template_to_tokenizer(self.tok)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.stop_ids = [self.tok.convert_tokens_to_ids(t) for t in STOP]
        self.model_id = model_id

    def stream(self, messages: list[dict], max_new_tokens: int = 384, temperature: float = 0.0):
        from transformers import TextIteratorStreamer

        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(**enc, streamer=streamer, max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids,
                  pad_token_id=self.tok.convert_tokens_to_ids("<|endoftext|>"), repetition_penalty=1.1)
        kw.update(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else kw.update(do_sample=False)
        Thread(target=self.model.generate, kwargs=kw, daemon=True).start()
        out = ""
        for piece in streamer:
            out += piece
            yield out


def history_to_messages(history: list, message: str, system: str) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system.strip() else []
    for turn in history:   # gradio "messages" format: {"role", "content"}
        if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant"):
            continue
        content = turn.get("content")
        if isinstance(content, list):   # gradio 6: list of {"type": "text", "text": ...} parts
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if isinstance(content, str) and content:
            msgs.append({"role": turn["role"], "content": content})
    msgs.append({"role": "user", "content": message})
    return msgs


def build_ui(chat: Chat, compare: Chat | None = None):
    import gradio as gr

    def respond(message, history, system, max_new_tokens, temperature):
        yield from chat.stream(history_to_messages(history, message, system), int(max_new_tokens), float(temperature))

    with gr.Blocks(title="Urdu–English compact assistant") as demo:
        gr.HTML(style_tag())
        gr.Markdown(f"## اردو–English assistant (Qwen2.5-0.5B → CPT → SFT)\nModel: `{chat.model_id}` · "
                    "Ask in Urdu for an Urdu answer, in English for an English answer. A 0.5 B model: expect mistakes.")
        with gr.Tab("Chat"):
            system = gr.Textbox(DEFAULT_SYSTEM_PROMPT, label="System prompt", lines=2, render=False)
            max_new = gr.Slider(32, 768, 384, step=32, label="Max new tokens", render=False)
            temp = gr.Slider(0.0, 1.2, 0.0, step=0.1, label="Temperature (0 = greedy)", render=False)
            gr.ChatInterface(respond, examples=[[e] for e in EXAMPLES],
                             additional_inputs=[system, max_new, temp], cache_examples=False,
                             chatbot=gr.Chatbot(height=460))
        if compare is not None:
            with gr.Tab("Compare with base → SFT (Q2)"):
                q = gr.Textbox(label="Prompt", placeholder=EXAMPLES[0])
                go = gr.Button("Generate both")
                with gr.Row():
                    a = gr.Textbox(label=f"CPT → SFT  ({chat.model_id})", lines=10)
                    b = gr.Textbox(label=f"base → SFT  ({compare.model_id})", lines=10)

                def both(prompt):
                    msgs = history_to_messages([], prompt, DEFAULT_SYSTEM_PROMPT)
                    ra = rb = ""
                    for ra in chat.stream(msgs):
                        yield ra, rb
                    for rb in compare.stream(msgs):
                        yield ra, rb

                go.click(both, q, [a, b])
                gr.Examples([[e] for e in EXAMPLES], q)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compare", nargs="?", const=DEFAULT_MODEL.replace("-sft", "-sft-from-base"),
                    help="also load the Q2 baseline for a side-by-side tab")
    ap.add_argument("--device")
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    chat = Chat(args.model, args.device)
    compare = Chat(args.compare, args.device) if args.compare else None
    build_ui(chat, compare).queue().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
