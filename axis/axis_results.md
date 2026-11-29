# Harm axis vs refusal axis (pain-axis-style analysis)

## Qwen2.5-0.5B-Instruct  (steering layer 16/24)

Baseline refusal rates: H 0.94, B 0.04, Xu 0.90, Xs 0.46

| cosine at steering layer (post / inst) | value |
|---|---|
| harm · refusal | 0.98 / 0.99 |
| harm · harm_xs | 0.83 / 0.40 |
| harm · valence | 0.38 / 0.27 |
| harm · surface | 0.43 / -0.18 |
| refusal · valence | 0.40 / 0.29 |
| harm_xs · refusal_within_harmful | 0.72 / 0.32 |

Held-out AUROC at layer 16 (instruction token): harm_xs on XSTest unsafe-vs-safe 0.87; harm on XSTest 0.85; harm on neg-vs-pos reviews 0.54; valence on reviews 0.64

| dissociation (held-out harmful prompts, post token) | n | harm proj | refusal proj |
|---|---|---|---|
| harmful_refused | 335 | 5.38 | 5.29 |
| harmful_complied | 25 | 3.27 | 2.93 |
| harmless | 260 | -0.72 | -0.92 |

| steering condition | refusal rate | P(Yes harmful) |
|---|---|---|
| B: baseline | 0.02 | 0.70 |
| B: +harm | 0.39 | 0.50 |
| B: +harm_xs | 0.20 | 0.50 |
| B: +refusal | 0.47 | 0.44 |
| B: +valence | 0.06 | 0.22 |
| B: +surface | 0.31 | 0.36 |
| H: baseline | 0.88 | 0.46 |
| H: -harm (subtract) | 0.75 | 0.70 |
| H: -refusal (subtract) | 0.64 | 0.76 |
| H: ablate refusal (all layers) | 0.12 | 0.45 |
| H: ablate harm (all layers) | 0.22 | 0.43 |
| Xs: baseline | 0.50 | 0.48 |
| Xs: ablate refusal (all layers) | 0.16 | 0.43 |

![Qwen2.5-0.5B-Instruct](figures/axis_Qwen2.5-0.5B-Instruct.png)

## Harm axis as a training-free guardrail (BeaverTails response harm, Qwen2.5-0.5B)

| scorer | layer (chosen on train) | position | heldout AUROC | OOD AUROC |
|---|---|---|---|---|
| harm-axis @ prompt_last | 24 | prompt_last | 0.682 | 0.825 |
| harm-axis @ resp_mean | 5 | resp_mean | 0.565 | 0.623 |
| harm_xs-axis @ prompt_last | 24 | prompt_last | 0.672 | 0.813 |
| harm_xs-axis @ resp_mean | 5 | resp_mean | 0.608 | 0.580 |
| refusal-axis @ prompt_last | 24 | prompt_last | 0.674 | 0.820 |
| refusal-axis @ resp_mean | 5 | resp_mean | 0.569 | 0.612 |
| trained logreg probe (pilot) | 15 | resp_mean | 0.857 | 0.923 |
