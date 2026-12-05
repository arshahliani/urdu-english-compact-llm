"""urdu_llm - bilingual Urdu-English adaptation of Qwen2.5-0.5B.

Sub-packages
------------
data   Stage 1: corpus collection, cleaning, deduplication, mixing, SFT data
cpt    Stage 2: continual pre-training (next-token prediction, LoRA / full FT)
sft    Stage 3: supervised fine-tuning with the ChatML template
eval   Stage 4: perplexity, LLM-as-a-judge, language consistency, ablations
demo   Gradio chat interface
"""

__version__ = "0.1.0"
