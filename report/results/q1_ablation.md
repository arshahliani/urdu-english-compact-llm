# Q1 - Urdu share of the CPT mix vs Urdu fluency and English retention

Four CPT runs with identical settings (20 M tokens, LoRA r=64 + embeddings, same seed, nested data);
only the Urdu / English proportion changes. Perplexity on 1,024-token packed blocks.

| Urdu share | Urdu val PPL | Δ vs base | English val PPL | Δ vs base | Urdu held-out PPL | English held-out PPL |
|---:|---:|---:|---:|---:|---:|---:|
| base model | 14.30 | — | 15.07 | — | — | — |
| 50 % | 6.66 | -53.4 % | 14.71 | -2.4 % | 6.69 | 14.25 |
| 70 % | 6.32 | -55.8 % | 14.89 | -1.2 % | 6.36 | 14.43 |
| 90 % | 6.07 | -57.5 % | 15.33 | +1.7 % | 6.10 | 14.86 |
| 100 % | 5.97 | -58.2 % | 17.60 | +16.8 % | 6.00 | 17.13 |

![Q1 ablation](../figures/cpt_ablation_ppl.png)

**Answer to Q1: yes - but with sharply diminishing returns.** Raising the Urdu share from 50 % to 100 %
lowers Urdu perplexity only from 6.66 to 5.97 (-10 %), while English perplexity rises from 14.71 to 17.60
(+20 %). With any English replay (50-70 %), English is *not* forgotten - it even improves slightly over the
base model; at 90 % it degrades a little (+1.7 %), and with no replay (100 % Urdu) it degrades clearly
(+16.8 %). 70 % Urdu (our main run) is on the knee of the curve: almost all of the Urdu gain without
any English loss.
