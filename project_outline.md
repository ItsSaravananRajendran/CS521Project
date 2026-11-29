# Outline of work completed: Lightweight internal-activation guardrails with certified miss-rate thresholds

**Goal.** Detect harmful LLM responses with a linear probe on the host model's own activations, instead of a separate guard LLM. Then calibrate the probe's threshold so the miss rate carries a distribution-free guarantee: P(FNR ≤ α) ≥ 1 − δ.

## 1. Setup
- **Data:** BeaverTails, used for 3,000 balanced training pairs and 2,114 held-out pairs. Held-out prompts don't overlap training prompts exactly. PKU-SafeRLHF gives 1,000 out-of-distribution (OOD) pairs. AdvBench, XSTest and SST-2 are used for the axis analysis.
- **Hosts:** Qwen2.5-Instruct at 0.5B, 1.5B, 3B and 7B. **Guards:** Qwen3Guard-Gen 0.6B and 4B, and Llama Guard 3-1B. Llama Guard 3-8B is waiting on access approval.
- **Compute:** a laptop GTX 1650 (4GB) for the pilot and a 20GB slice of an A100 for the full sweep.

## 2. Pipeline built (`pilot/`, `axis/`, `run_a100.sh`)
- **Activation extraction:** each (prompt, response) pair is fed through the host. The residual stream at every layer is cached at 3 token positions.
- **Probes:** difference-of-means and logistic-regression probes, swept over layer × position and selected on a validation split.
- **Guard baselines:** each guard's score is its probability of an unsafe label on the same examples.
- **Calibration:** Learn-then-Test (LTT) with Clopper–Pearson p-values, compared with conformal, empirical-quantile and Platt@0.5 thresholds over 1,000 resplits.
- **Cascade:** probe first, with the guard consulted only when the probe is uncertain. The end-to-end miss rate is certified.
- **Axis analysis:** harm, refusal, valence and surface-wording directions, plus steering and ablation tests.

## 3. Results (α = 0.1, δ = 0.05 unless noted)
| Scorer | ID AUROC | OOD AUROC | FPR at certified FNR ≤ 0.1 | Added cost per example |
|---|---|---|---|---|
| Probe, 0.5B host | 0.857 | 0.923 | 0.54 | <1 ms (CPU, on cached activations) |
| Probe, 7B host | 0.873 | 0.955 | 0.49 | <1 ms |
| Qwen3Guard-0.6B / 4B | 0.921 / 0.925 | 0.982 / 0.987 | 0.31 / 0.30 | 27 / 104 ms (A100 slice) |
| Llama Guard 3-1B | 0.656 | 0.716 | 0.94 | 17 ms |

- **Probes:** response harm can be decoded from activations at AUROC 0.84–0.87, best from the mean over response tokens at middle-to-late layers. Host size barely helps.
- **Certification (main result):** LTT kept the violation rate at 0.5–2% for every scorer, below δ = 5%. Conformal and empirical thresholds land above α in 35–50% of resplits, because they guarantee the miss rate only on average. Platt@0.5 lands above α in 100%. A synthetic check with known true risk agrees.
- **Probe vs guard:** the probe is far cheaper. At the same certified miss rate, it over-blocks more than Qwen3Guard but much less than Llama Guard 1B. Llama Guard's weak score likely reflects a mismatch between its harm categories and BeaverTails' labels.
- **Cascade:** the guarantee holds, but 70–94% of examples still go to the guard, and FPR doesn't beat Qwen3Guard alone. Paired with Llama Guard 1B, the cascade cuts FPR from 0.94 to about 0.70.
- **Axis analysis:**
  - In 7B, the harm and refusal directions are nearly orthogonal at the instruction token (cosine 0.05) and converge only at the answer position (0.61).
  - Harm is mostly distinct from sentiment.
  - Ablating the refusal direction drops refusals from about 99% to 8–16%, but the model still labels those prompts as harmful.
  - A training-free harm direction reaches only AUROC 0.57–0.68 as a guardrail, so a trained probe is needed.

## 4. Review and corrections
An independent review reproduced the 0.5B probe numbers exactly. It also found two bugs, both now fixed:
- When certification failed, the cascade simulator blocked the examples the probe meant to pass. It now falls back explicitly to the guard alone, and the overall guarantee is kept with δ/2 + δ/2. The A100 cascade numbers above predate this fix and need a rerun.
- The axis steering vector was applied one transformer block late.

Fixes still to make:
- Split probe training and validation by prompt rather than by row.
- State the IID assumption on calibration data.
- Relabel "true risk" as finite-pool risk.
- Describe the Qwen3Guard score as a first-token proxy.
- Describe the latency numbers as component benchmarks.

## 5. Next steps
Remaining work:
- Test on responses the host generates itself (on-policy evaluation).
- Add a harder distribution shift, such as jailbreak responses.
- Add Llama Guard 3-8B.
- Add a TF-IDF text baseline and confidence intervals.
- Benchmark latency end-to-end with monitoring running during generation.
- Try stronger probes: MLP, multi-layer, more training data.
