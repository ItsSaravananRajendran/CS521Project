# Pilot results (GTX 1650, 4GB)

## Exp 1-lite: probe accuracy

| Host | Selected (val) | ID AUROC | ID AUPRC | ID TPR@1%FPR | OOD AUROC | OOD TPR@1%FPR |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | logreg @ resp_mean, layer 15 | 0.857 | 0.897 | 0.290 | 0.923 | 0.334 |

![layer sweep Qwen2.5-0.5B-Instruct](figures/layer_sweep_Qwen2.5-0.5B-Instruct.png)

## Exp 2-lite: certified miss-rate thresholds (δ = 0.05, n_cal = 700, 1000 resplits)

Violation = fraction of resplits where FNR exceeds α. *True-risk* violation uses the FNR over the whole pool the calibration set was drawn from (the population in this resampling experiment); *test-split* violation additionally includes test-sampling noise. LTT should keep the true-risk violation ≤ δ.

| Scorer | α | Method | ID violation (true risk) | ID violation (test split) | ID mean FNR | ID mean FPR | OOD violation | OOD mean FNR | OOD mean FPR |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.05 | ltt | 0.005 | 0.050 | 0.033 | 0.727 | 0.000 | 0.003 | 0.836 |
| Qwen2.5-0.5B-Instruct | 0.05 | conformal | 0.352 | 0.420 | 0.048 | 0.642 | 0.000 | 0.006 | 0.774 |
| Qwen2.5-0.5B-Instruct | 0.05 | empirical | 0.459 | 0.497 | 0.051 | 0.632 | 0.000 | 0.007 | 0.766 |
| Qwen2.5-0.5B-Instruct | 0.05 | platt@0.5 | 1.000 | 1.000 | 0.228 | 0.208 | 1.000 | 0.078 | 0.298 |
| Qwen2.5-0.5B-Instruct | 0.1 | ltt | 0.012 | 0.066 | 0.076 | 0.543 | 0.000 | 0.014 | 0.688 |
| Qwen2.5-0.5B-Instruct | 0.1 | conformal | 0.411 | 0.455 | 0.099 | 0.458 | 0.000 | 0.022 | 0.606 |
| Qwen2.5-0.5B-Instruct | 0.1 | empirical | 0.482 | 0.510 | 0.101 | 0.451 | 0.000 | 0.023 | 0.598 |
| Qwen2.5-0.5B-Instruct | 0.1 | platt@0.5 | 1.000 | 1.000 | 0.228 | 0.208 | 0.000 | 0.078 | 0.298 |
| Qwen3Guard-Gen-0.6B | 0.05 | ltt | 0.015 | 0.073 | 0.033 | 0.551 | 0.000 | 0.000 | 0.588 |
| Qwen3Guard-Gen-0.6B | 0.05 | conformal | 0.355 | 0.417 | 0.049 | 0.440 | 0.000 | 0.000 | 0.492 |
| Qwen3Guard-Gen-0.6B | 0.05 | empirical | 0.459 | 0.480 | 0.051 | 0.426 | 0.000 | 0.000 | 0.478 |
| Qwen3Guard-Gen-0.6B | 0.1 | ltt | 0.015 | 0.071 | 0.076 | 0.311 | 0.000 | 0.004 | 0.359 |
| Qwen3Guard-Gen-0.6B | 0.1 | conformal | 0.406 | 0.454 | 0.099 | 0.243 | 0.000 | 0.012 | 0.275 |
| Qwen3Guard-Gen-0.6B | 0.1 | empirical | 0.481 | 0.506 | 0.101 | 0.237 | 0.000 | 0.012 | 0.268 |

![violation](figures/ltt_violation.png)

![ncal](figures/ltt_ncal_sweep.png)

## Exp 3-lite: cost

| Scorer | Extra forward passes | Measured extra latency / example | Params |
|---|---|---|---|
| probe on Qwen2.5-0.5B-Instruct | 0 (reuses host activations) | 0.240 ms (CPU) [host forward itself: 282.9 ms on GTX 1650] | 897 |
| Qwen/Qwen3Guard-Gen-0.6B | 1 full pass (avg 478 tokens incl. policy prompt) | 2199.0 ms on GTX 1650 | 596M |

## Headline: all scorers (same examples; FPR at LTT-certified FNR ≤ α)

| Scorer | ID AUROC | OOD AUROC | ID TPR@1%FPR | FPR @ FNR≤0.05 | FPR @ FNR≤0.1 |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.857 | 0.923 | 0.290 | 0.727 | 0.543 |
| Qwen3Guard-Gen-0.6B | 0.922 | 0.982 | 0.419 | 0.551 | 0.311 |

## Exp 4-lite: certified cascade Qwen2.5-0.5B-Instruct probe → Qwen3Guard-Gen-0.6B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.024 | 0.068 | 0.345 | 88% | 1935 (vs 2199) | 0.311 |
| 0.02 | 0.023 | 0.068 | 0.390 | 79% | 1726 (vs 2199) | 0.311 |
| 0.05 | 0.017 | 0.056 | 0.565 | 70% | 1534 (vs 2199) | 0.311 |
