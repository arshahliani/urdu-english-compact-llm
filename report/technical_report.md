---
title: "Adapting a Compact LLM to Urdu: Continual Pre-Training and Bilingual Instruction Tuning of Qwen2.5-0.5B"
---

# Adapting a Compact LLM to Urdu: Continual Pre-Training and Bilingual Instruction Tuning of Qwen2.5-0.5B

<p class="authors">Semester project, Large Language Models · Code: github.com/arshahliani/urdu-english-compact-llm ·
Models: huggingface.co/arehmanshahliani</p>

**Abstract.** We adapt the 0.5 B-parameter base model Qwen2.5-0.5B into a bilingual Urdu–English assistant
with two post-pre-training stages: (1) LoRA continual pre-training (CPT) on 60 M tokens of a newly built,
cleaned Urdu corpus mixed with 30 % English replay, and (2) supervised fine-tuning (SFT) on 40 k bilingual
ChatML conversations with an assistant-only loss. CPT lowers Urdu perplexity from 14.30 to 5.16 (−64 %) while
English perplexity is unchanged (15.07 → 14.98). A four-run ablation shows that a larger Urdu share helps Urdu
with sharply diminishing returns and hurts English only once the replay buffer disappears (+17 % English
perplexity at 100 % Urdu). Starting SFT from the CPT model instead of the base model lowers the SFT
validation loss at every step (1.020 vs 1.076) and is preferred by a blind Gemini judge on 32 of 46 decided prompts (sign test p = 0.011), most clearly for translation; on 60 bilingual prompts the final model scores 7.5/10 versus 5.5 for Qwen2.5-0.5B-Instruct and answers in the requested language 100 % of the time (Instruct: 83 %). We also identify and fix a failure mode
specific to LoRA fine-tuning of base models with tied embeddings: the never-trained `<|im_end|>` embedding
prevents the model from stopping, which a 1,792-parameter calibration stage repairs (stop accuracy 0 % → 92 %).

## 1 Introduction

Urdu has more than 230 million speakers but is poorly served by compact open models: the Qwen2.5 tokenizer
needs 3.04 tokens per Urdu word versus 1.12 per English word on comparable text, a sign of how little Urdu
the base model has seen. Small models matter for this language community because they run on laptops and
cheap GPUs. We ask how far a 0.5 B model can be pushed with a student-scale compute budget (free Kaggle
2×T4 GPUs, 30 GPU-hours per week) and study two questions:

* **Q1.** Does a larger Urdu share in the CPT mix improve Urdu fluency at the expense of English?
* **Q2.** Does CPT → SFT beat direct SFT of the base model?

Our final model is compared with the untouched base model and the official Qwen2.5-0.5B-Instruct using
held-out perplexity, an LLM-as-a-judge on 60 bilingual prompts, chrF++, and response-language consistency.

## 2 Data

**Urdu CPT corpus.** We rebuilt the corpus from our Assignment 1 collectors (a polite Express News crawler and
the A1 Urdu normaliser) and added public sources: Urdu Wikipedia (2023-11 dump), CC-100 Urdu and the UFAL
Urdu corpus. Every document passes markup stripping, mojibake repair, Unicode normalisation, an Urdu line
filter, exact deduplication, boilerplate-line removal, quality filters (length, repeated n-grams, symbol
ratio, script) and MinHash-LSH near-duplicate removal (Jaccard ≥ 0.8 on word 5-grams). Splitting by document
hash *after* deduplication gives 254 M training tokens (200,859 documents), a validation set (1.2 M tokens)
and a held-out set (2.6 M tokens) that never overlap.

| Source | Genre | Kept docs | Kept tokens |
|---|---|---:|---:|
| Urdu Wikipedia | encyclopedia | 80,928 | 103.4 M |
| CC-100 Urdu | web | 89,293 | 105.6 M |
| UFAL Urdu | news / religion / blogs | 31,960 | 46.4 M |
| Express News (own crawl) | news | 1,677 | 2.1 M |

**English replay.** 20 M tokens of FineWeb-Edu (70 %) and English Wikipedia (30 %), with their own validation
and held-out splits. **CPT mixes** are built at the token level: the main mix has 60 M tokens with 70 % Urdu;
the four ablation mixes (50/70/90/100 % Urdu, 20 M tokens each) are *nested* — prefixes of the same seeded,
shuffled pools — so they differ only in proportion, not in which documents were drawn.

**SFT data.** 40,476 ChatML conversations (14 M tokens, 58 % Urdu answers) from Urdu-Instruct, Aya (Urdu),
UrSum and SmolTalk. We enforce *language consistency in the data*: the expected answer language is derived
from the instruction (or the requested target language for translation) and examples answered in the wrong
language are dropped. SFT examples sharing any 8-gram with an evaluation prompt are removed.

**Evaluation prompts.** 60 original prompts — QA, summarisation and translation × Urdu/English (10 each) —
with reference answers, written for this project and versioned in the repository.

## 3 Method

**Continual pre-training.** Documents are packed with an EOS separator into 1,024-token blocks. We train LoRA
adapters (r = 64, α = 128) on all attention and MLP projections *and* the tied embedding/output matrix, with a
10× lower learning rate for the embeddings (2e-5 vs 2e-4): the Urdu token embeddings are the weakest part of
the base model, but updating them aggressively risks English. The global batch is 65,536 tokens (2 GPUs × 2
sequences × 16 accumulation steps), cosine schedule with 3 % warm-up, fp16 mixed precision with gradient
checkpointing. Urdu and English validation loss are measured at step 0 (the base model) and every 100 steps.
The main run uses the 60 M-token, 70 % Urdu mix (916 steps, 6.1 h); each Q1 ablation uses 20 M tokens.

**Supervised fine-tuning.** We use TRL's `SFTTrainer` with our ChatML template, whose `{% generation %}` markers
restrict the loss to assistant tokens, including the closing `<|im_end|>`. A bilingual system prompt asks the
model to reply in the user's language. LoRA r = 64 on all linear layers, LR 1e-4 cosine, 32 conversations per
step, 2 epochs (2,530 steps, ≈ 195 min). Instead of packing — which without flash-attention on a T4 would let
packed conversations attend to each other — we use length-grouped batches with random batch order. The two Q2
runs share every setting except the starting weights (merged CPT model vs. original base), which a unit test
enforces.

**Stop-token calibration.** After SFT, both models produced correct answers but never stopped. The cause:
Qwen2.5-0.5B *base* never trained the ChatML control tokens. The embedding row of `<|im_end|>` is identical
(cosine 1.000, equal norm) to the rows of 5,012 never-used tokens, and because input and output embeddings are
tied and frozen during LoRA SFT, the logit of `<|im_end|>` is always tied with thousands of junk tokens. The
LoRA layers cannot single it out, so at the end of an answer the model emits arbitrary rare tokens. We add a
short stage that trains **only the two rows** of `<|im_start|>`/`<|im_end|>` (1,792 parameters, everything else
frozen, 200 steps, same assistant-only loss) and measure *stop accuracy* — how often `<|im_end|>` is the top
prediction where the reference answer ends. It rises from 0 % to 91.7 % (CPT→SFT) and 92.3 % (base→SFT); the
median rank of `<|im_end|>` at those positions falls from 41–46 to 0. Both Q2 models receive the identical
calibration.

**Evaluation protocol.** *Perplexity* uses a sliding window (1,024 tokens, stride 512) over the first 1 M
tokens of each held-out set, so every token is scored once with ≥ 512 tokens of context. *Generation*: all
models receive the same ChatML prompt with the bilingual system prompt and decode greedily; because that prompt mentions Urdu, which derails the small Instruct model even on English questions, Qwen2.5-0.5B-Instruct is also run with its own chat template and default system prompt ("own prompt") (repetition penalty
1.1, ≤ 384 new tokens). *Automatic metrics*: response-language consistency (script-based language ID of the
answer vs. the expected language), stop rate and chrF++ against the references. *LLM-as-a-judge*: Gemini
(`gemini-3.5-flash-lite`; `gemini-2.5-flash` is retired for new API keys) scores all answers to a prompt together, under anonymous labels in a seeded random order,
1–10 for helpfulness, correctness, fluency and language consistency; every prompt is judged twice with the
order reversed, and the two scores are averaged to cancel position bias.

## 4 Results

### 4.1 Continual pre-training and Q1

![CPT loss curves](figures/cpt_u70_loss_curves.png)
<p class="cap">Figure 1. Main CPT run (70 % Urdu): Urdu and English validation loss; step 0 is the base model.</p>

Figure 1 shows the main run: Urdu validation loss falls steadily (perplexity 14.30 → 5.16) while English stays
flat (15.07 → 14.98). The held-out sets agree (Urdu 5.18, English 14.51).

| Urdu share | Urdu val PPL | Δ vs base | English val PPL | Δ vs base |
|---:|---:|---:|---:|---:|
| base model | 14.30 | — | 15.07 | — |
| 50 % | 6.66 | −53.4 % | 14.71 | −2.4 % |
| 70 % | 6.32 | −55.8 % | 14.89 | −1.2 % |
| 90 % | 6.07 | −57.5 % | 15.33 | +1.7 % |
| 100 % | 5.97 | −58.2 % | 17.60 | +16.8 % |

**Answer to Q1: yes, but with sharply diminishing returns.** Going from 50 % to 100 % Urdu lowers Urdu
perplexity by only 10 % (6.66 → 5.97) but raises English perplexity by 20 % (14.71 → 17.60). With 50–70 %
Urdu, English does not degrade at all — it improves slightly, plausibly because FineWeb-Edu is cleaner than
much of the base model's web data. Forgetting appears at 90 % and becomes clear only without replay. Since
most of the Urdu gain is already achieved at 50 %, the 70 % mix sits on the knee of the trade-off, which is
why we chose it for the main run.

![Q1 ablation](figures/cpt_ablation_ppl.png)
<p class="cap">Figure 2. Q1: validation perplexity vs Urdu share of the CPT mix (20 M tokens per run); dashed line = base model.</p>

### 4.2 Supervised fine-tuning and Q2

![Q2 validation loss](figures/sft_q2_val_loss.png)
<p class="cap">Figure 3. Q2: SFT validation loss from the CPT model vs from the base model (identical data and settings).</p>

On the same bilingual validation set, the CPT-initialised model starts lower (1.469 vs 1.753) and stays lower
at every evaluation step, ending at 1.020 vs 1.076 (perplexity 2.77 vs 2.93). The gap narrows during SFT but
does not close: 81 k conversations do not make up for 60 M tokens of Urdu pre-training.

### 4.3 Evaluation against the baselines

| Model | Urdu PPL | English PPL | Judge (1–10) | Urdu prompts | English prompts | Right language | Stops | chrF++ transl. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 11.51 | 13.43 | 3.5 | 2.3 | 4.7 | 55 % | 22 % | 4.1 |
| Qwen2.5-0.5B-Instruct, our prompt | 12.18 | 14.04 | 4.1 | 3.6 | 4.5 | 72 % | 87 % | 9.2 |
| Qwen2.5-0.5B-Instruct, own prompt | (same) | (same) | 5.5 | 3.2 | 7.8 | 83 % | 73 % | 9.9 |
| CPT only (not a chat model) | **4.76** | 13.45 | — | — | — | — | — | — |
| base → SFT (Q2 baseline) | 7.90 | 14.61 | 7.2 | 5.6 | 8.8 | **100 %** | 98 % | 37.8 |
| **CPT → SFT (final)** | 5.16 | 14.47 | **7.5** | **6.0** | **9.0** | **100 %** | **100 %** | **46.2** |

<p class="cap">Held-out perplexity (sliding window, 1 M tokens per language) and results on the 60
bilingual prompts. Judge = mean of helpfulness, correctness, fluency and language consistency over both answer
orders; right language = automatic script-based check.</p>

![Judge scores](figures/eval_judge_scores.png)
<p class="cap">Figure 4. Judge scores by prompt language and task.</p>

**Perplexity.** The sliding-window numbers are lower than the block-level numbers of §4.1 because every token
now has ≥ 512 tokens of context, but the picture is the same: CPT cuts Urdu perplexity by 59 % (11.51 → 4.76)
at unchanged English perplexity. SFT costs some language-modelling fit in both models, but the CPT-initialised
model keeps most of its Urdu advantage (5.16 vs 7.90).

**Baselines.** The base model rambles (it stops in only 22 % of answers) and answers in the wrong language
almost half the time. Instruct is a strong *English* assistant when given its own prompt (7.8 on English
prompts) but a weak *Urdu* one (3.2): its Urdu answers are mostly not fluent, and its translations score low.
Under our bilingual prompt, mentioning Urdu derails it into broken Urdu even for English questions (4.5). Both
of our SFT models beat it in both languages; the final model wins 38 of 57 decided prompts against Instruct
with its own prompt.

**Q2 — CPT → SFT vs direct SFT.** The CPT-initialised model has a higher judge score (7.5 vs 7.2), is preferred
on 32 prompts against 14 (14 ties; sign test p = 0.011), and stops and answers in the right language on every
prompt. The average margin is small (+0.33; bootstrap 95 % CI −0.04 to +0.68) because the gain is concentrated:
on **translation** CPT → SFT wins 13 prompts and loses none (judge 7.9 vs 7.0, chrF++ 46.2 vs 37.8, both
directions), and on Urdu summarisation it wins 8 to 2, while QA and English summarisation are a draw.
Qualitatively, the CPT model gets more Urdu facts right (it names Allama Iqbal as the national poet where the
baseline says Muhammad Ali Jinnah) but both models still hallucinate details such as book titles.

**Judge reliability.** Scores barely depend on where an answer is placed (mean 5.4–5.7 across the five
positions), and the 31 judgements that the stronger `gemini-3.5-flash` made before its free daily quota ran
out agree closely with `gemini-3.5-flash-lite` (Pearson r = 0.97 on per-answer scores; same preference on
97 % of 258 answer pairs).

## 5 Discussion

**Answers to the research questions.** *Q1:* more Urdu helps Urdu with sharply diminishing returns and costs
English once replay drops below ~30 %. *Q2:* yes — CPT before SFT gives a lower Urdu perplexity (5.16 vs 7.90),
a lower SFT loss, and a judged preference that is significant across prompts and largest where knowledge of
Urdu matters most (translation, Urdu summaries). Where the task is mainly English or the answer is short QA,
SFT alone already gets the small model as far as CPT does.

**What worked.** Training the embeddings during CPT (with a low learning rate) and English replay together
gave a large Urdu gain at no English cost. Enforcing language consistency in the SFT data was enough for the
models to answer in the user's language without any special decoding.

**What we would change.** The stop-token problem is avoidable: making the `<|im_start|>`/`<|im_end|>` rows
trainable during SFT (or starting from the Instruct model's rows) fixes it in one stage. We discovered it only
in generated samples — the validation loss looked healthy — which argues for generation-based checks during
training, not only loss.

**Limitations.** A 0.5 B model hallucinates names, dates and numbers. Our 60 evaluation prompts are enough to
see large differences but not small ones; the judge is itself an LLM with its own biases (we use blind,
order-balanced judging, a second judge and position checks to limit them); Instruct with its own prompt was generated
on CPU in fp32, the other models on T4 GPUs with fp16 autocast. The Urdu
corpus is dominated by encyclopedic and news text, so conversational and regional Urdu are under-represented.

## 6 Conclusion

Within the free Kaggle quota (about 24 GPU-session hours on 2×T4), a 0.5 B base model becomes a usable bilingual assistant: Urdu perplexity
drops by 64 % with no English loss, and the instruction-tuned model answers in the user's language and stops
correctly. Both research questions have clear answers: the Urdu share has steeply diminishing returns and
needs English replay (Q1), and CPT before SFT helps (Q2). Weights, code, data-building scripts, evaluation
outputs and a Gradio demo are public.

## References

Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115. ·
Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. ·
Gururangan et al. (2020). *Don't Stop Pretraining.* ACL. ·
Ibrahim et al. (2024). *Simple and Scalable Strategies to Continually Pre-train Large Language Models.* TMLR. ·
Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS. ·
Popović (2017). *chrF++: words helping character n-grams.* WMT. ·
Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale (CC-100).* ACL. ·
Penedo et al. (2024). *The FineWeb Datasets.* NeurIPS. · von Werra et al. (2020). *TRL.*
