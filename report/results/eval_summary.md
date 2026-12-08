# Evaluation summary

Judge: `gemini-3.5-flash-lite`, 60 prompts.

## Perplexity (held-out, sliding window 1,024 / stride 512)

| Model | Urdu PPL | English PPL |
|---|---:|---:|
| Qwen2.5-0.5B (base) | 11.51 | 13.43 |
| Qwen2.5-0.5B-Instruct | 12.18 | 14.04 |
| CPT (ours) | 4.76 | 13.45 |
| base → SFT (Q2) | 7.90 | 14.61 |
| CPT → SFT (final) | 5.16 | 14.47 |

## Generation on 60 bilingual prompts

| Model | Judge overall | Urdu prompts | English prompts | Helpful | Correct | Fluent | Lang. (judge) | Lang. consistency (auto) | Stops | chrF++ QA | chrF++ summ. | chrF++ transl. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 3.5 | 2.3 | 4.7 | 2.5 | 2.8 | 2.8 | 5.8 | 55.0 % | 21.7 % | 8.7 | 18.6 | 4.1 |
| Instruct, our prompt | 4.1 | 3.6 | 4.5 | 2.7 | 3.1 | 3.9 | 6.5 | 71.7 % | 86.7 % | 11.6 | 32.0 | 9.2 |
| Instruct, own prompt | 5.5 | 3.2 | 7.8 | 4.2 | 4.5 | 5.7 | 7.8 | 83.3 % | 73.3 % | 23.3 | 37.0 | 9.9 |
| base → SFT (Q2) | 7.2 | 5.6 | 8.8 | 5.9 | 5.8 | 7.2 | 9.8 | 100.0 % | 98.3 % | 34.7 | 36.9 | 37.8 |
| CPT → SFT (final) | 7.5 | 6.0 | 9.0 | 6.2 | 6.2 | 7.8 | 9.8 | 100.0 % | 100.0 % | 32.7 | 34.2 | 46.2 |

Second judge `gemini-3.5-flash` on 31 shared judgements: Pearson r = 0.97 (per-answer overall score); same preference on 97 % of 258 answer pairs.

## Pairwise (per-prompt judge score, 60 prompts, both answer orders)

| Comparison | Wins | Losses | Ties | Win rate |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) vs Instruct, our prompt | 15 | 40 | 5 | 29 % |
| Qwen2.5-0.5B (base) vs Instruct, own prompt | 11 | 42 | 7 | 24 % |
| Qwen2.5-0.5B (base) vs base → SFT (Q2) | 2 | 55 | 3 | 6 % |
| Qwen2.5-0.5B (base) vs CPT → SFT (final) | 4 | 53 | 3 | 9 % |
| Instruct, our prompt vs Instruct, own prompt | 27 | 25 | 8 | 52 % |
| Instruct, our prompt vs base → SFT (Q2) | 13 | 46 | 1 | 22 % |
| Instruct, our prompt vs CPT → SFT (final) | 13 | 47 | 0 | 22 % |
| Instruct, own prompt vs base → SFT (Q2) | 18 | 38 | 4 | 33 % |
| Instruct, own prompt vs CPT → SFT (final) | 19 | 38 | 3 | 34 % |
| base → SFT (Q2) vs CPT → SFT (final) | 14 | 32 | 14 | 35 % |
