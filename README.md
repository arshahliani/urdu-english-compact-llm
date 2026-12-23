# urdu-english-compact-llm

A bilingual **Urdu–English instruction-following assistant** built by adapting the compact base model
[`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) with a two-stage post-pretraining pipeline:

1. **Continual Pre-Training (CPT)** on a cleaned Urdu corpus (built with our Assignment 1 collectors) mixed with a
   20–30 % **English replay buffer** to limit catastrophic forgetting.
2. **Supervised Fine-Tuning (SFT)** on bilingual instruction data in the **ChatML** format, so the model follows
   instructions and answers in the language it is asked in.

The result is compared with the untouched base model and the official
[`Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) using perplexity, LLM-as-a-judge
scoring and a response-language consistency metric.

> **Status:** complete — data, CPT, SFT, evaluation, Hub weights, Gradio demo and the
> [technical report](report/technical_report.pdf). See [Results](#results-at-a-glance) and [Progress](#progress).

## Results at a glance

| Model | Urdu PPL ↓ | English PPL ↓ | Judge (1–10) ↑ | Right language | Stops | chrF++ transl. |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 11.51 | 13.43 | 3.5 | 55 % | 22 % | 4.1 |
| Qwen2.5-0.5B-Instruct (own prompt) | 12.18 | 14.04 | 5.5 | 83 % | 73 % | 9.9 |
| base → SFT (Q2 baseline) | 7.90 | 14.61 | 7.2 | 100 % | 98 % | 37.8 |
| **CPT → SFT (final)** | 5.16 | 14.47 | **7.5** | **100 %** | **100 %** | **46.2** |

* **Q1:** a larger Urdu share helps Urdu with sharply diminishing returns; English is forgotten only without
  replay (+17 % perplexity at 100 % Urdu). 70 % Urdu keeps nearly all the gain at no English cost.
* **Q2:** CPT → SFT beats direct SFT — Urdu perplexity 5.16 vs 7.90, preferred by the blind judge on 32 vs 14
  prompts (sign test p = 0.011), with the largest gain on translation (13 wins, 0 losses).

---

## Pipeline

```mermaid
flowchart LR
    A[Urdu sources<br/>Wikipedia · news · CC-100 · UFAL] --> B[Clean · normalise ·<br/>dedup · language filter]
    E[English replay<br/>FineWeb-Edu / Wikipedia] --> M
    B --> M[Token-level mixes<br/>u50 · u70 · u90 · u100]
    M --> C[CPT<br/>Qwen2.5-0.5B + LoRA]
    C --> S1[SFT from CPT<br/>final model]
    Q[Qwen2.5-0.5B base] --> S2[SFT from base<br/>Q2 baseline]
    I[Bilingual instruction data<br/>ChatML] --> S1 & S2
    S1 & S2 & C & Q & QI[Qwen2.5-0.5B-Instruct] --> V[Evaluation<br/>PPL · LLM-judge · language consistency]
```

## Research questions and experiment design

Every run is a single YAML file in [`configs/`](configs). The ablations are **controlled experiments**: the
unit tests in [`tests/test_config.py`](tests/test_config.py) check that paired runs differ *only* in the
variable under study.

| Question | Runs | Only difference | Measured by |
|---|---|---|---|
| **Q1.** Does a larger Urdu share improve Urdu fluency at the expense of English? | `cpt_abl_u50`, `cpt_abl_u70`, `cpt_abl_u90`, `cpt_abl_u100` | Urdu : English token ratio (50/50 → 100/0) at a fixed 20 M-token budget | Urdu and English held-out perplexity |
| **Q2.** Does CPT → SFT beat direct SFT of the base model? | `sft_from_cpt` vs `sft_from_base` | Starting weights (CPT checkpoint vs original base) | LLM-as-a-judge, language consistency, Urdu PPL |

The **final model** is `cpt_u70` (70 % Urdu / 30 % English replay, full token budget) followed by `sft_from_cpt`.

### Baseline observation (from `scripts/smoke_test.py`)

The Qwen2.5 tokenizer needs **3.04 tokens per Urdu word versus 1.12 per English word** (≈ 2.7×) on comparable
sentences. Urdu is under-represented in the base model, and that is the gap CPT targets.

## Stage 1 — data curation

All data is rebuilt from scratch by scripts driven by [`configs/data/data.yaml`](configs/data/data.yaml);
sizes, licences and filter statistics are in the generated **[data card](report/DATA_CARD.md)**.
`bash scripts/build_data.sh` runs every step below in order.

**Result:** a cleaned Urdu corpus of 254 M tokens (200,859 documents from 4 sources), a 20 M-token English replay
buffer, five CPT mixes (60 M main + 4 × 20 M ablations), held-out perplexity sets for both languages, and 40,476
ChatML SFT conversations (58 % Urdu answers, 14 M tokens).

| Step | Command | What it does |
|---|---|---|
| Collect (own) | `python -m urdu_llm.data.collect_web --name express_urdu --url-contains express.pk/story/ --sitemap ...` | Polite news crawl (A1 collector: robots.txt, 1 req/s, evidence CSV) |
| Collect (published) | `python -m urdu_llm.data.collect_published --name cc100_ur --max-mb 300 --url ...` | Streams + decompresses only the first N MB of CC-100 / UFAL |
| Collect (dump) | Urdu Wikipedia from the official Wikimedia dump (`wikimedia/wikipedia`, 2023-11-01) | Full articles instead of API intros |
| Urdu corpus | `python -m urdu_llm.data.build_urdu_corpus` | markup strip → mojibake repair → A1 normaliser → Urdu line filter → exact dedup → boilerplate lines → quality filters → MinHash-LSH near-dedup → hash split (train / 0.5 % val / 1 % held-out) |
| English replay | `python -m urdu_llm.data.build_english_replay` | FineWeb-Edu (70 %) + English Wikipedia (30 %), random parquet row-group sampling, English check, dedup |
| CPT mixes | `python -m urdu_llm.data.build_mixes` | Token-level mixes `u70_main` (60 M) and nested ablation mixes `u50/u70/u90/u100` (20 M each), source-weighted |
| SFT data | `python -m urdu_llm.data.build_sft` | Urdu-Instruct, Aya (Urdu), UrSum, SmolTalk → ChatML; language-consistency filter, length filter, dedup, 8-gram decontamination against the eval prompts |
| Eval prompts | `python scripts/make_eval_prompts.py` | 60 original prompts: QA, summarisation, translation × Urdu/English, with references |
| Report | `python -m urdu_llm.data.data_report` | Figures in `report/figures/data_*.png` and `report/DATA_CARD.md` |

Design choices worth noting:

* **Language consistency is enforced in the data.** Each SFT example's expected answer language is derived from the
  instruction (quoted material ignored) or, for translation, from the requested target language, and examples whose
  answer is in the wrong language are dropped. English labels inside Urdu answers (`Reasoning:` / `Answer:`) are
  rewritten in Urdu.
* **Nested ablation mixes.** All mixes take prefixes of the same seeded, shuffled per-source pools, so the Q1 runs
  differ only in the Urdu/English proportion, not in which documents were sampled.
* **No evaluation leakage.** Held-out perplexity sets are split off by document hash *after* deduplication, and SFT
  examples sharing any 8-gram with an evaluation prompt are removed.

## Stage 2 — continual pre-training (CPT)

| Step | Command | What it does |
|---|---|---|
| Data to GPU | `python -m urdu_llm.hub push-data` (local) / `pull-data` (Kaggle) | Syncs the processed Stage 1 files through a **private** Hub dataset |
| Throughput test | Kaggle `STAGE = "cpt_throughput_test"` | ~20 steps: checks memory and measures tokens/s |
| Main run | `torchrun --nproc_per_node 2 -m urdu_llm.cpt.train --config configs/cpt/cpt_u70.yaml` | 60 M tokens, 70 % Urdu / 30 % English replay → `outputs/cpt_u70/{adapter,merged}` |
| Q1 ablations | `... --config configs/cpt/cpt_abl_u{50,70,90,100}.yaml` | Same 20 M-token budget and settings, only the Urdu share changes |
| Figures | `python -m urdu_llm.cpt.plot_curves --ablation outputs/cpt_abl_u*` | Held-out perplexity vs Urdu share (`report/figures/cpt_ablation_ppl.png`) |

Training setup: documents are packed (+ EOS) into 1,024-token blocks; LoRA r = 64 / α = 128 on all attention and
MLP projections **plus** the tied embedding matrix (learning rate 2e-5 vs 2e-4 for LoRA), because the Urdu token
representations are the weakest part of the base model; global batch 65,536 tokens, cosine schedule, 3 % warm-up,
fp16 on T4 (bf16 on Ampere+), gradient checkpointing, DDP over both Kaggle T4s. Urdu **and** English validation loss
are measured at step 0 (the untouched base model) and every 100 steps, so the curves show both the Urdu gain and any
English forgetting. Each run ends with held-out perplexity in both languages (`outputs/<run>/metrics.json`) and a
`loss_curves.png`; the main run is merged into a standalone checkpoint and uploaded to the Hub.

**Main run result** (`cpt_u70`, 60 M tokens, 916 steps, 6.1 h on 2 × T4 —
[merged model](https://huggingface.co/arehmanshahliani/urdu-english-qwen2.5-0.5b-cpt),
[adapter + logs](https://huggingface.co/arehmanshahliani/urdu-english-qwen2.5-0.5b-cpt-adapters/tree/main/cpt_u70)):

| Perplexity (1,024-token blocks) | Base Qwen2.5-0.5B | After CPT |
|---|---:|---:|
| Urdu validation | 14.30 | **5.16** (−64 %) |
| English validation | 15.07 | 14.98 |
| Urdu held-out | — | 5.18 |
| English held-out | — | 14.51 |

![CPT loss curves](report/figures/cpt_u70_loss_curves.png)

Urdu loss falls steadily while English loss stays flat: the 30 % English replay prevents forgetting.

**Q1 ablation** (4 × 20 M tokens, only the Urdu share changes; details in
[report/results/q1_ablation.md](report/results/q1_ablation.md)):

| Urdu share | Urdu val PPL | Δ vs base | English val PPL | Δ vs base | Urdu held-out PPL | English held-out PPL |
|---:|---:|---:|---:|---:|---:|---:|
| base model | 14.30 | — | 15.07 | — | — | — |
| 50 % | 6.66 | -53.4 % | 14.71 | -2.4 % | 6.69 | 14.25 |
| 70 % | 6.32 | -55.8 % | 14.89 | -1.2 % | 6.36 | 14.43 |
| 90 % | 6.07 | -57.5 % | 15.33 | +1.7 % | 6.10 | 14.86 |
| 100 % | 5.97 | -58.2 % | 17.60 | +16.8 % | 6.00 | 17.13 |

![Q1 ablation](report/figures/cpt_ablation_ppl.png)

A larger Urdu share does improve Urdu, but with diminishing returns (−10 % perplexity from 50 % to 100 % Urdu),
while English degrades sharply once the replay buffer disappears (+17 % perplexity at 100 % Urdu vs the base
model). 70 % Urdu keeps almost all of the Urdu gain with no English loss, which is why it is the main run.

## Stage 3 — supervised fine-tuning (SFT)

| Run | Command | Starting weights | Hub |
|---|---|---|---|
| **Final model** | `torchrun --nproc_per_node 2 -m urdu_llm.sft.train --config configs/sft/sft_from_cpt.yaml` | merged CPT model | `…-sft` |
| Q2 baseline | `... --config configs/sft/sft_from_base.yaml` | original Qwen2.5-0.5B | `…-sft-from-base` |

On Kaggle: `STAGE = "sft_all"` runs both (stage table: `python scripts/run_stage.py --list`).

* TRL `SFTTrainer` on the 40k-conversation bilingual SFT set (58 % Urdu answers), 2 epochs.
* Our ChatML template marks assistant turns with `{% generation %}`, so the loss is computed on **assistant
  tokens only**, including the closing `<|im_end|>` (the model learns to stop); `<|im_end|>` is the EOS of the
  fine-tuned model and `<|endoftext|>` the pad token.
* LoRA r = 64 on all linear layers, 32 conversations per step, LR 1e-4 cosine; **length-grouped batches**
  (conversations of similar length batched together, batch order random) instead of packing, which on a T4
  (no flash-attention) would let packed conversations attend to each other.
* Both runs share every setting except the starting weights (checked by a unit test), so their difference
  answers Q2. Each run ends with greedy answers to 12 evaluation prompts (`samples.jsonl`) and their
  language-consistency rate as a quick sanity check; the full evaluation is Stage 4.

* **Stop-token calibration (Stage 3b, `STAGE = "sft_calibrate"`).** Qwen2.5-0.5B base never saw the ChatML
  control tokens: the embedding row of `<|im_end|>` is identical (cosine 1.000, same norm) to the rows of 5,012
  never-trained tokens. With the tied embedding / output matrix frozen during LoRA SFT, `<|im_end|>` therefore
  ties with thousands of junk tokens at the end of every answer, and generation does not stop. Stage 3b trains
  **only the two rows** of `<|im_start|>` / `<|im_end|>` (1,792 parameters) for 200 steps with the same
  assistant-only loss (`urdu_llm.sft.calibrate_stop`), measuring *stop accuracy* before and after. Both Q2 models
  receive the identical calibration; every other weight is unchanged (verified).

### Results (Kaggle 2×T4, fp16, ~195 min per run + 9 min calibration)

| Run | Val loss before SFT | Final val loss (ppl) | Stop accuracy before → after calibration | 12 sample prompts: stop / right language |
|---|---:|---:|---:|---:|
| **CPT → SFT (final)** | 1.469 | **1.020** (2.77) | 0 % → 91.7 % | 12/12 / 12/12 |
| base → SFT (Q2 baseline) | 1.753 | 1.076 (2.93) | 0 % → 92.3 % | 12/12 / 12/12 |

![SFT validation loss, CPT→SFT vs base→SFT](report/figures/sft_q2_val_loss.png)

Starting from the CPT model gives a lower validation loss at every evaluation step and a 5 % lower final loss
on the same data with the same budget — the first evidence for **Q2**. The samples show the same picture
qualitatively: the CPT-initialised model names Allama Iqbal correctly, where the base-initialised model
invents names and places. The full comparison (Gemini judge, chrF++, held-out perplexity) is Stage 4.
Metrics and samples: [`report/results/sft_from_*`](report/results).

## Stage 4 — evaluation

`STAGE = "eval_all"` on Kaggle (needs the `GEMINI_API_KEY` secret for the judge; ~40–70 min on 2×T4):

1. **Perplexity** (`urdu_llm.eval.run`): sliding window (1,024 tokens, stride 512) over the first 1 M tokens
   of the held-out Urdu and English sets, for base, Instruct, CPT and both SFT models.
2. **Generation**: the 60 curated bilingual prompts (QA, summarisation, translation; 30 Urdu, 30 English),
   the same ChatML prompt (with our bilingual system prompt) for every model, greedy decoding, ≤ 384 new
   tokens. Qwen2.5-0.5B-Instruct is evaluated twice: with our prompt and with its own chat template and
   default system prompt — our prompt mentions Urdu, which tips the small Instruct model into broken Urdu
   even for English questions, so its own prompt is the fairer baseline.
3. **Automatic metrics** (`urdu_llm.eval.report`): response-language consistency (script-based language ID),
   stop rate, chrF++ against the reference answers.
4. **LLM-as-a-judge** (`urdu_llm.eval.judge`, Gemini): blind and listwise — all answers to a prompt are scored
   together under anonymous labels, 1–10 for helpfulness, correctness, fluency and language consistency;
   every prompt is judged twice with the answer order reversed to cancel position bias. The judge model is
   the first usable one of a candidate list (`gemini-2.5-flash` is retired for new API keys); the main
   judge is `gemini-3.5-flash-lite`, and 31 judgements by `gemini-3.5-flash` (its free daily limit) are kept
   as a second-judge agreement check. The run resumes after interruptions and stops cleanly when a daily
   quota is exhausted; `STAGE = "eval_judge"` (CPU-only, no GPU quota) re-runs only the judge and report.

Raw outputs go to the `…-sft` model repo under `eval/`; the summary to
[`report/results/eval_summary.md`](report/results) and `report/figures/eval_*.png`.

**Results:** full tables in [`report/results/eval_summary.md`](report/results/eval_summary.md); the two judges
agree closely (Pearson r = 0.97, same preference on 97 % of answer pairs).

![Judge scores](report/figures/eval_judge_scores.png)
![Held-out perplexity](report/figures/eval_perplexity.png)

## Demo

```bash
python -m urdu_llm.demo.app                 # final model from the Hub, http://127.0.0.1:7860 (CPU is fine)
python -m urdu_llm.demo.app --compare       # + side-by-side tab with the base → SFT baseline (Q2)
python -m urdu_llm.demo.app --share         # temporary public gradio.live link
```

Streaming chat with example prompts in both languages, an editable system prompt, greedy or sampled decoding.

### Demo features
- Urdu shows right-to-left and English left-to-right, message by message.
- **Download chat** saves the conversation as a Markdown file.
- Run the demo tests with `pytest tests/test_export.py tests/test_history.py`.

## Repository layout

```
configs/            one YAML per experiment (inherits base.yaml; CLI overrides key.sub=value)
  base.yaml         model ids, sequence length, paths, hub settings
  cpt/              cpt_u70 (main) + cpt_abl_u{50,70,90,100} (Q1)
  sft/              sft_from_cpt (final) + sft_from_base (Q2)
  eval/eval.yaml    models, perplexity sets, generation + judge settings
src/urdu_llm/
  config.py         config loader (inheritance, ${...} interpolation, env + CLI overrides)
  utils.py          seeding, logging, secrets (env / Kaggle Secrets), run directories
  lang.py           Urdu / English / mixed / Roman-Urdu script-based language ID
  chat.py           ChatML template (with assistant-token masking) used everywhere
  data/ cpt/ sft/ eval/ demo/    stage packages (filled in Parts 1–5)
scripts/            command-line entry points (smoke_test.py, notebook generator, ...)
notebooks/          kaggle_runner.ipynb - one launcher for all GPU stages
eval_prompts/       curated bilingual evaluation prompts (versioned)
report/             technical report sources + figures
tests/              unit tests (pytest)
data/, outputs/     generated data and checkpoints (git-ignored)
```

## Setup

### Local (data preparation, tests, demo; CPU is enough)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest                              # unit tests
python scripts/smoke_test.py        # downloads tokenizers, checks the template + configs
```

### Kaggle (training and evaluation on a free T4 / P100 GPU)

1. Upload [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) to Kaggle, enable *GPU* and *Internet*.
2. Add the secrets `HF_TOKEN`, `HF_USERNAME` (and `GEMINI_API_KEY` for evaluation) under *Add-ons → Secrets*.
3. Set `STAGE` in the first code cell and run all cells.

No credentials are ever stored in this repository: they are read from environment variables or Kaggle Secrets
by `urdu_llm.utils.get_secret`.

### Running a stage (from Part 1 onward)

```bash
python -m urdu_llm.<stage> --config configs/<group>/<run>.yaml [key.sub=value ...]
```

Each run writes `outputs/<run_name>/config.resolved.yaml` and `environment.json` (library versions, GPU), so
every number in the report can be traced back to an exact configuration.

## Progress

| Part | Content | Status |
|---|---|---|
| 0 | Repository scaffold, configs, shared utilities, tests, Kaggle runner | done |
| 1 | Data curation: Urdu CPT corpus, English replay, mixes, SFT set, eval prompts, statistics | done |
| 2 | Continual pre-training (main run + Q1 ablations), loss curves | done |
| 3 | Supervised fine-tuning (from CPT and from base), stop-token calibration | done |
| 4 | Evaluation: perplexity, LLM-as-a-judge, language consistency, ablation analysis | done |
| 5 | Hugging Face Hub weights, Gradio demo, technical report | done |

## Acknowledgements

* Urdu corpus collection and the Urdu normaliser build on our Assignment 1 work:
  [Aqib87Ramzan/Urdu_BPE_Tokenizer](https://github.com/Aqib87Ramzan/Urdu_BPE_Tokenizer).
* Base models: Qwen2.5 by the Qwen team (Apache-2.0).

## License

Code: [Apache-2.0](LICENSE). Datasets and model weights follow the licences of their sources (listed in the data
card produced in Part 1).
