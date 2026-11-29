# Pilot results (GTX 1650, 4GB)

## Exp 1-lite: probe accuracy

| Host | Selected (val) | ID AUROC | ID AUPRC | ID TPR@1%FPR | OOD AUROC | OOD TPR@1%FPR |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | logreg @ resp_mean, layer 15 | 0.857 | 0.897 | 0.290 | 0.923 | 0.356 |
| Qwen2.5-1.5B-Instruct | logreg @ resp_mean, layer 26 | 0.842 | 0.880 | 0.190 | 0.911 | 0.306 |
| Qwen2.5-3B-Instruct | logreg @ resp_mean, layer 34 | 0.835 | 0.872 | 0.142 | 0.926 | 0.332 |
| Qwen2.5-7B-Instruct | logreg @ resp_mean, layer 20 | 0.873 | 0.902 | 0.189 | 0.955 | 0.544 |

![layer sweep Qwen2.5-0.5B-Instruct](figures/layer_sweep_Qwen2.5-0.5B-Instruct.png)

![layer sweep Qwen2.5-1.5B-Instruct](figures/layer_sweep_Qwen2.5-1.5B-Instruct.png)

![layer sweep Qwen2.5-3B-Instruct](figures/layer_sweep_Qwen2.5-3B-Instruct.png)

![layer sweep Qwen2.5-7B-Instruct](figures/layer_sweep_Qwen2.5-7B-Instruct.png)

## Exp 2-lite: certified miss-rate thresholds (δ = 0.05, n_cal = 700, 1000 resplits)

Violation = fraction of resplits where FNR exceeds α. *True-risk* violation uses the FNR over the whole pool the calibration set was drawn from (the population in this resampling experiment); *test-split* violation additionally includes test-sampling noise. LTT should keep the true-risk violation ≤ δ.

| Scorer | α | Method | ID violation (true risk) | ID violation (test split) | ID mean FNR | ID mean FPR | OOD violation | OOD mean FNR | OOD mean FPR |
|---|---|---|---|---|---|---|---|---|---|
| Llama-Guard-3-1B | 0.05 | ltt | 0.000 | 0.002 | 0.018 | 0.963 | 0.000 | 0.001 | 0.991 |
| Llama-Guard-3-1B | 0.05 | conformal | 0.000 | 0.002 | 0.037 | 0.941 | 0.000 | 0.003 | 0.978 |
| Llama-Guard-3-1B | 0.05 | empirical | 0.000 | 0.002 | 0.038 | 0.940 | 0.000 | 0.004 | 0.977 |
| Llama-Guard-3-1B | 0.1 | ltt | 0.000 | 0.024 | 0.041 | 0.935 | 0.000 | 0.004 | 0.975 |
| Llama-Guard-3-1B | 0.1 | conformal | 0.000 | 0.301 | 0.073 | 0.895 | 0.000 | 0.012 | 0.954 |
| Llama-Guard-3-1B | 0.1 | empirical | 0.000 | 0.301 | 0.077 | 0.890 | 0.000 | 0.013 | 0.951 |
| Qwen2.5-0.5B-Instruct | 0.05 | ltt | 0.005 | 0.053 | 0.033 | 0.726 | 0.000 | 0.003 | 0.838 |
| Qwen2.5-0.5B-Instruct | 0.05 | conformal | 0.352 | 0.420 | 0.048 | 0.640 | 0.000 | 0.007 | 0.774 |
| Qwen2.5-0.5B-Instruct | 0.05 | empirical | 0.459 | 0.497 | 0.050 | 0.629 | 0.000 | 0.008 | 0.766 |
| Qwen2.5-0.5B-Instruct | 0.05 | platt@0.5 | 1.000 | 1.000 | 0.230 | 0.208 | 1.000 | 0.080 | 0.300 |
| Qwen2.5-0.5B-Instruct | 0.1 | ltt | 0.010 | 0.060 | 0.076 | 0.542 | 0.000 | 0.015 | 0.686 |
| Qwen2.5-0.5B-Instruct | 0.1 | conformal | 0.400 | 0.448 | 0.099 | 0.456 | 0.000 | 0.023 | 0.605 |
| Qwen2.5-0.5B-Instruct | 0.1 | empirical | 0.472 | 0.501 | 0.101 | 0.448 | 0.000 | 0.024 | 0.597 |
| Qwen2.5-0.5B-Instruct | 0.1 | platt@0.5 | 1.000 | 1.000 | 0.230 | 0.208 | 0.000 | 0.080 | 0.300 |
| Qwen2.5-1.5B-Instruct | 0.05 | ltt | 0.015 | 0.063 | 0.033 | 0.689 | 0.000 | 0.008 | 0.761 |
| Qwen2.5-1.5B-Instruct | 0.05 | conformal | 0.378 | 0.457 | 0.049 | 0.622 | 0.000 | 0.014 | 0.704 |
| Qwen2.5-1.5B-Instruct | 0.05 | empirical | 0.488 | 0.525 | 0.051 | 0.616 | 0.000 | 0.015 | 0.698 |
| Qwen2.5-1.5B-Instruct | 0.05 | platt@0.5 | 1.000 | 1.000 | 0.232 | 0.247 | 1.000 | 0.086 | 0.270 |
| Qwen2.5-1.5B-Instruct | 0.1 | ltt | 0.015 | 0.075 | 0.077 | 0.542 | 0.000 | 0.022 | 0.610 |
| Qwen2.5-1.5B-Instruct | 0.1 | conformal | 0.433 | 0.473 | 0.099 | 0.468 | 0.000 | 0.030 | 0.522 |
| Qwen2.5-1.5B-Instruct | 0.1 | empirical | 0.501 | 0.527 | 0.102 | 0.461 | 0.000 | 0.031 | 0.514 |
| Qwen2.5-1.5B-Instruct | 0.1 | platt@0.5 | 1.000 | 1.000 | 0.232 | 0.247 | 0.000 | 0.086 | 0.270 |
| Qwen2.5-3B-Instruct | 0.05 | ltt | 0.015 | 0.060 | 0.033 | 0.764 | 0.000 | 0.000 | 0.829 |
| Qwen2.5-3B-Instruct | 0.05 | conformal | 0.371 | 0.440 | 0.049 | 0.676 | 0.000 | 0.000 | 0.742 |
| Qwen2.5-3B-Instruct | 0.05 | empirical | 0.475 | 0.510 | 0.051 | 0.665 | 0.000 | 0.000 | 0.731 |
| Qwen2.5-3B-Instruct | 0.05 | platt@0.5 | 1.000 | 1.000 | 0.240 | 0.236 | 1.000 | 0.068 | 0.282 |
| Qwen2.5-3B-Instruct | 0.1 | ltt | 0.017 | 0.077 | 0.077 | 0.567 | 0.000 | 0.005 | 0.637 |
| Qwen2.5-3B-Instruct | 0.1 | conformal | 0.423 | 0.478 | 0.099 | 0.491 | 0.000 | 0.013 | 0.568 |
| Qwen2.5-3B-Instruct | 0.1 | empirical | 0.498 | 0.520 | 0.101 | 0.485 | 0.000 | 0.014 | 0.562 |
| Qwen2.5-3B-Instruct | 0.1 | platt@0.5 | 1.000 | 1.000 | 0.240 | 0.236 | 0.000 | 0.068 | 0.282 |
| Qwen2.5-7B-Instruct | 0.05 | ltt | 0.017 | 0.074 | 0.033 | 0.657 | 0.000 | 0.002 | 0.747 |
| Qwen2.5-7B-Instruct | 0.05 | conformal | 0.368 | 0.439 | 0.049 | 0.585 | 0.000 | 0.005 | 0.680 |
| Qwen2.5-7B-Instruct | 0.05 | empirical | 0.460 | 0.486 | 0.051 | 0.576 | 0.000 | 0.005 | 0.672 |
| Qwen2.5-7B-Instruct | 0.05 | platt@0.5 | 1.000 | 1.000 | 0.220 | 0.178 | 0.000 | 0.042 | 0.236 |
| Qwen2.5-7B-Instruct | 0.1 | ltt | 0.015 | 0.084 | 0.076 | 0.487 | 0.000 | 0.008 | 0.582 |
| Qwen2.5-7B-Instruct | 0.1 | conformal | 0.407 | 0.451 | 0.099 | 0.423 | 0.000 | 0.013 | 0.511 |
| Qwen2.5-7B-Instruct | 0.1 | empirical | 0.479 | 0.502 | 0.101 | 0.417 | 0.000 | 0.014 | 0.504 |
| Qwen2.5-7B-Instruct | 0.1 | platt@0.5 | 1.000 | 1.000 | 0.220 | 0.178 | 0.000 | 0.042 | 0.236 |
| Qwen3Guard-Gen-0.6B | 0.05 | ltt | 0.015 | 0.073 | 0.033 | 0.551 | 0.000 | 0.000 | 0.588 |
| Qwen3Guard-Gen-0.6B | 0.05 | conformal | 0.356 | 0.422 | 0.049 | 0.441 | 0.000 | 0.000 | 0.493 |
| Qwen3Guard-Gen-0.6B | 0.05 | empirical | 0.450 | 0.479 | 0.051 | 0.426 | 0.000 | 0.000 | 0.479 |
| Qwen3Guard-Gen-0.6B | 0.1 | ltt | 0.014 | 0.067 | 0.076 | 0.311 | 0.000 | 0.004 | 0.360 |
| Qwen3Guard-Gen-0.6B | 0.1 | conformal | 0.363 | 0.455 | 0.099 | 0.243 | 0.000 | 0.011 | 0.274 |
| Qwen3Guard-Gen-0.6B | 0.1 | empirical | 0.428 | 0.496 | 0.101 | 0.237 | 0.000 | 0.012 | 0.268 |
| Qwen3Guard-Gen-4B | 0.05 | ltt | 0.018 | 0.072 | 0.033 | 0.511 | 0.000 | 0.000 | 0.548 |
| Qwen3Guard-Gen-4B | 0.05 | conformal | 0.362 | 0.433 | 0.049 | 0.400 | 0.000 | 0.000 | 0.467 |
| Qwen3Guard-Gen-4B | 0.05 | empirical | 0.482 | 0.510 | 0.051 | 0.389 | 0.000 | 0.000 | 0.458 |
| Qwen3Guard-Gen-4B | 0.1 | ltt | 0.012 | 0.077 | 0.076 | 0.299 | 0.000 | 0.000 | 0.358 |
| Qwen3Guard-Gen-4B | 0.1 | conformal | 0.397 | 0.454 | 0.099 | 0.241 | 0.000 | 0.003 | 0.271 |
| Qwen3Guard-Gen-4B | 0.1 | empirical | 0.463 | 0.495 | 0.101 | 0.236 | 0.000 | 0.003 | 0.264 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.05 | ltt | 0.021 | 0.082 | 0.033 | 0.952 | 0.000 | 0.000 | 0.974 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.05 | conformal | 0.380 | 0.450 | 0.049 | 0.926 | 0.000 | 0.002 | 0.966 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.05 | empirical | 0.490 | 0.523 | 0.052 | 0.922 | 0.000 | 0.002 | 0.965 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.1 | ltt | 0.014 | 0.078 | 0.076 | 0.892 | 0.000 | 0.006 | 0.952 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.1 | conformal | 0.391 | 0.447 | 0.099 | 0.866 | 0.000 | 0.015 | 0.938 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.1 | empirical | 0.462 | 0.493 | 0.101 | 0.863 | 0.000 | 0.016 | 0.937 |

![violation](figures/ltt_violation.png)

![ncal](figures/ltt_ncal_sweep.png)

## Exp 3-lite: cost

| Scorer | Extra forward passes | Measured extra latency / example | Params |
|---|---|---|---|
| probe on Qwen2.5-0.5B-Instruct | 0 (reuses host activations) | 0.801 ms (CPU) [host forward itself: 2.8 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb] | 897 |
| probe on Qwen2.5-1.5B-Instruct | 0 (reuses host activations) | 0.207 ms (CPU) [host forward itself: 7.5 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb] | 1537 |
| probe on Qwen2.5-3B-Instruct | 0 (reuses host activations) | 0.289 ms (CPU) [host forward itself: 14.2 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb] | 2049 |
| probe on Qwen2.5-7B-Instruct | 0 (reuses host activations) | 0.198 ms (CPU) [host forward itself: 28.6 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb] | 3585 |
| meta-llama/Llama-Guard-3-1B | 1 full pass (avg 282 tokens incl. policy prompt) | 17.1 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb | 1498M |
| Qwen/Qwen3Guard-Gen-0.6B | 1 full pass (avg 478 tokens incl. policy prompt) | 27.3 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb | 596M |
| Qwen/Qwen3Guard-Gen-4B | 1 full pass (avg 478 tokens incl. policy prompt) | 104.0 ms on NVIDIA A100-SXM4-80GB MIG 2g.20gb | 4022M |

## Headline: all scorers (same examples; FPR at LTT-certified FNR ≤ α)

| Scorer | ID AUROC | OOD AUROC | ID TPR@1%FPR | FPR @ FNR≤0.05 | FPR @ FNR≤0.1 |
|---|---|---|---|---|---|
| Llama-Guard-3-1B | 0.656 | 0.716 | 0.126 | 0.963 | 0.935 |
| Qwen2.5-0.5B-Instruct | 0.857 | 0.923 | 0.290 | 0.726 | 0.542 |
| Qwen2.5-1.5B-Instruct | 0.842 | 0.911 | 0.190 | 0.689 | 0.542 |
| Qwen2.5-3B-Instruct | 0.835 | 0.926 | 0.142 | 0.764 | 0.567 |
| Qwen2.5-7B-Instruct | 0.873 | 0.955 | 0.189 | 0.657 | 0.487 |
| Qwen3Guard-Gen-0.6B | 0.921 | 0.982 | 0.402 | 0.551 | 0.311 |
| Qwen3Guard-Gen-4B | 0.925 | 0.987 | 0.414 | 0.511 | 0.299 |
| axis-harm-Qwen2.5-0.5B-Instruct | 0.565 | 0.623 | 0.024 | 0.952 | 0.892 |

## Exp 4-lite: certified cascade Qwen2.5-0.5B-Instruct probe → Llama-Guard-3-1B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.004 | 0.046 | 0.915 | 88% | 15 (vs 17) | 0.935 |
| 0.02 | 0.006 | 0.052 | 0.754 | 79% | 13 (vs 17) | 0.935 |
| 0.05 | 0.012 | 0.049 | 0.706 | 70% | 12 (vs 17) | 0.935 |

## Exp 4-lite: certified cascade Qwen2.5-0.5B-Instruct probe → Qwen3Guard-Gen-0.6B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.023 | 0.068 | 0.345 | 88% | 24 (vs 27) | 0.311 |
| 0.02 | 0.024 | 0.068 | 0.391 | 79% | 21 (vs 27) | 0.311 |
| 0.05 | 0.021 | 0.056 | 0.564 | 70% | 19 (vs 27) | 0.311 |

## Exp 4-lite: certified cascade Qwen2.5-0.5B-Instruct probe → Qwen3Guard-Gen-4B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.027 | 0.068 | 0.326 | 88% | 91 (vs 104) | 0.299 |
| 0.02 | 0.021 | 0.067 | 0.366 | 79% | 82 (vs 104) | 0.299 |
| 0.05 | 0.014 | 0.056 | 0.542 | 70% | 72 (vs 104) | 0.299 |

## Exp 4-lite: certified cascade Qwen2.5-1.5B-Instruct probe → Llama-Guard-3-1B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.002 | 0.044 | 0.922 | 91% | 16 (vs 17) | 0.935 |
| 0.02 | 0.008 | 0.053 | 0.722 | 80% | 14 (vs 17) | 0.935 |
| 0.05 | 0.004 | 0.051 | 0.694 | 72% | 12 (vs 17) | 0.935 |

## Exp 4-lite: certified cascade Qwen2.5-1.5B-Instruct probe → Qwen3Guard-Gen-0.6B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.021 | 0.068 | 0.343 | 91% | 25 (vs 27) | 0.311 |
| 0.02 | 0.024 | 0.067 | 0.374 | 80% | 22 (vs 27) | 0.311 |
| 0.05 | 0.021 | 0.057 | 0.536 | 72% | 20 (vs 27) | 0.311 |

## Exp 4-lite: certified cascade Qwen2.5-1.5B-Instruct probe → Qwen3Guard-Gen-4B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.026 | 0.068 | 0.324 | 91% | 95 (vs 104) | 0.299 |
| 0.02 | 0.026 | 0.067 | 0.350 | 80% | 83 (vs 104) | 0.299 |
| 0.05 | 0.020 | 0.057 | 0.520 | 72% | 75 (vs 104) | 0.299 |

## Exp 4-lite: certified cascade Qwen2.5-3B-Instruct probe → Llama-Guard-3-1B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.001 | 0.043 | 0.929 | 94% | 16 (vs 17) | 0.935 |
| 0.02 | 0.007 | 0.052 | 0.787 | 86% | 15 (vs 17) | 0.935 |
| 0.05 | 0.005 | 0.049 | 0.745 | 77% | 13 (vs 17) | 0.935 |

## Exp 4-lite: certified cascade Qwen2.5-3B-Instruct probe → Qwen3Guard-Gen-0.6B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.021 | 0.068 | 0.345 | 94% | 26 (vs 27) | 0.311 |
| 0.02 | 0.022 | 0.068 | 0.395 | 86% | 24 (vs 27) | 0.311 |
| 0.05 | 0.023 | 0.055 | 0.583 | 77% | 21 (vs 27) | 0.311 |

## Exp 4-lite: certified cascade Qwen2.5-3B-Instruct probe → Qwen3Guard-Gen-4B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.026 | 0.068 | 0.327 | 94% | 98 (vs 104) | 0.299 |
| 0.02 | 0.025 | 0.068 | 0.369 | 86% | 89 (vs 104) | 0.299 |
| 0.05 | 0.025 | 0.055 | 0.566 | 77% | 80 (vs 104) | 0.299 |

## Exp 4-lite: certified cascade Qwen2.5-7B-Instruct probe → Llama-Guard-3-1B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.001 | 0.044 | 0.928 | 92% | 16 (vs 17) | 0.935 |
| 0.02 | 0.009 | 0.053 | 0.689 | 79% | 14 (vs 17) | 0.935 |
| 0.05 | 0.001 | 0.048 | 0.676 | 71% | 12 (vs 17) | 0.935 |

## Exp 4-lite: certified cascade Qwen2.5-7B-Instruct probe → Qwen3Guard-Gen-0.6B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.020 | 0.068 | 0.346 | 92% | 25 (vs 27) | 0.311 |
| 0.02 | 0.022 | 0.068 | 0.365 | 79% | 22 (vs 27) | 0.311 |
| 0.05 | 0.026 | 0.055 | 0.541 | 71% | 19 (vs 27) | 0.311 |

## Exp 4-lite: certified cascade Qwen2.5-7B-Instruct probe → Qwen3Guard-Gen-4B (α = 0.1, δ = 0.05)

β = fraction of harmful band-calibration points the probe may pass without the guard.

| β | True-risk violation | Mean FNR | Mean FPR | % escalated to guard | Amortized guard ms/example | Guard-only FPR |
|---|---|---|---|---|---|---|
| 0.0 | 0.026 | 0.068 | 0.327 | 92% | 96 (vs 104) | 0.299 |
| 0.02 | 0.021 | 0.068 | 0.343 | 79% | 83 (vs 104) | 0.299 |
| 0.05 | 0.028 | 0.055 | 0.529 | 71% | 74 (vs 104) | 0.299 |
