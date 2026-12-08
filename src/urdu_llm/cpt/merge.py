"""Fold a CPT adapter (LoRA + trained embedding matrix) into the base model.

    python -m urdu_llm.cpt.merge --adapter outputs/cpt_u70/adapter --out outputs/cpt_u70/merged

The result is an ordinary ``transformers`` checkpoint (bf16 safetensors), so
Stage 3 (SFT), evaluation and the demo can load it without ``peft``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..utils import get_logger

log = get_logger("urdu_llm.cpt.merge")
EMBED_FILE = "embed_tokens.safetensors"


def merge_adapter(base_id: str, adapter_dir: str | Path, out_dir: str | Path, dtype: str = "bfloat16") -> Path:
    import torch
    from peft import PeftModel
    from ..utils import disable_incompatible_torchao

    disable_incompatible_torchao()
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir, out_dir = Path(adapter_dir), Path(out_dir)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32)
    emb_file = adapter_dir / EMBED_FILE
    if emb_file.exists():
        weight = load_file(str(emb_file))["weight"]
        emb = model.get_input_embeddings()
        if emb.weight.shape != weight.shape:
            raise ValueError(f"embedding shape mismatch {tuple(weight.shape)} vs {tuple(emb.weight.shape)}")
        with torch.no_grad():
            emb.weight.copy_(weight)   # tied -> also the LM head
        log.info("loaded trained embeddings from %s", emb_file.name)
    model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model = model.to(getattr(torch, dtype))
    model.config.use_cache = True
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists()
                                  else base_id).save_pretrained(str(out_dir))
    log.info("merged model saved to %s", out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()
    merge_adapter(args.base, args.adapter, args.out, args.dtype)


if __name__ == "__main__":
    main()
