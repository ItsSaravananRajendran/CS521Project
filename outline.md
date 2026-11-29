# Certified Activation-Probe Guardrails: Progress Outline

**Goal.** Detect harmful LLM responses with a linear probe on the host model's own activations, instead of a separate guard LLM [2,7]. Choose the probe's threshold with a distribution-free method so its miss rate is certified [30]. Prior work shows harm probes are cheap and accurate [10,16,18,22], but none certifies the miss rate. The statistical tools are not new: Learn-then-Test [30], Neyman–Pearson thresholding [50], and certified judge cascades [36] already give such guarantees. We therefore frame the contribution as applying them to safety guardrails and empirically studying utility and cost under a common PAC miss-rate constraint.

**Data.** BeaverTails [37]: 3,000 balanced training pairs and 2,114 held-out pairs, with no prompt overlap between them. PKU-SafeRLHF [38]: 1,000 pairs used as a distribution-shift test set.

**1. Probes (Exp 1).**
- Hosts: Qwen2.5-Instruct 0.5B/1.5B/3B/7B [44].
- Each response is fed through the host. We cache the residual stream at every layer, at three token positions (last prompt token, last response token, response mean).
- Probes: difference-of-means [1] and logistic regression [11], selected on a validation split.
- Results: the best is logistic regression on the response mean at 60–75% depth. ID AUROC 0.84–0.87, OOD 0.91–0.96. Gains with host size are small and not monotone.

**2. Certified thresholds (Exp 2).**
- Method: Learn-then-Test [30] with Clopper–Pearson binomial p-values [46] and fixed-sequence testing, giving P(FNR ≤ α) ≥ 1−δ. This is the same high-probability guarantee as the Neyman–Pearson umbrella algorithm [50], here with harmful responses as the protected class (δ = 0.05, n_cal = 700, 1,000 resplits).
- LTT's violation rate is ≤ 0.021 for every scorer.
- Split conformal [28] and empirical quantiles exceed α in 35–50% of resplits. They meet only a marginal guarantee, not the high-probability one. Platt@0.5 always exceeds α.
- The cost of the guarantee is over-blocking: FPR 0.49–0.57 at certified FNR ≤ 0.1.

**3. Probe vs. guard models (Exp 3), on the same examples and certified operating point.**
- Qwen3Guard-0.6B/4B [7]: AUROC 0.92. FPR 0.30–0.31 at certified FNR ≤ 0.1, so they beat the best probe (0.49).
- Llama Guard 3-1B [2,45]: AUROC 0.66. Likely cause: its taxonomy doesn't match BeaverTails' labels.
- Cost on an A100 slice: probe scoring < 1 ms (CPU, on cached activations) vs. 17–104 ms per guard forward pass. Both are amortized component benchmarks, not end-to-end serving latency.

**4. Certified cascade (Exp 4).**
- Policy: the probe passes or blocks confident cases and escalates the rest to the guard, adapting Cascaded Selective Evaluation [36] (exact binomial bound plus fixed-sequence testing) from a selective human-agreement risk to an end-to-end miss rate with no human fallback. Probe cascades without guarantees appear in [10,18]. Two policies, the cascade and a guard-only fallback, are each certified at δ/2.
- Results (0.5B probe → Qwen3Guard-0.6B): the guarantee holds (violation ≤ 0.011), but FPR is 0.37–0.44 vs. 0.31 for the guard alone, with 79–88% of cases escalated.
- With the weaker Llama Guard 1B, the cascade lowers FPR from 0.94 to 0.68–0.71 (pre-fix run; to be rerun).
- On the shift set, no violations were observed. That shift is easier than the ID data, so it doesn't certify robustness [34].

**5. Harm vs. refusal analysis.**
- Prompts: AdvBench [49], Alpaca [48], XSTest [42], SST-2 [47].
- Harm and refusal directions are nearly orthogonal at the instruction token (cosine 0.05 on 7B) and converge at the answer position, consistent with [13].
- Harm is distinct from sentiment (cosine ≈ 0.25). Removing the direction at every layer cuts refusals from about 1.0 to ≤ 0.16, replicating [1].
- A training-free harm direction used as a guardrail reaches only AUROC 0.57–0.68, which justifies training a response probe.

**Known limitations and next steps.**
- Off-policy responses: on-policy evaluation is needed.
- The probe's train/validation split shares prompts; switch to prompt-grouped splits.
- The binomial bound assumes IID calibration examples, and repeated prompts blur what one independent sample is.
- Steering layer selection is biased. One steering bug is fixed and those rows await a rerun.
- Adaptive attacks are out of scope for the guarantee [25].
- Planned additions: Llama Guard 3-8B, a TF-IDF baseline, confidence intervals, and a harder distribution shift [39,41].

---
<sub>
[1] Arditi et al., NeurIPS 2024, arXiv:2406.11717 ·
[2] Inan et al., Llama Guard, arXiv:2312.06674 ·
[7] Qwen Team, Qwen3Guard, arXiv:2510.14276 ·
[10] Cunningham et al., Constitutional Classifiers++, arXiv:2601.04603 ·
[11] Alain & Bengio, arXiv:1610.01644 ·
[13] Zhao et al., LLMs Encode Harmfulness and Refusal Separately, arXiv:2507.11878 ·
[16] Wu et al., Legilimens, CCS 2024, arXiv:2408.15488 ·
[18] McKenzie et al., NeurIPS 2025, arXiv:2506.10805 ·
[22] Khatri et al., arXiv:2609.19472 ·
[25] Bailey et al., ICLR 2026, arXiv:2412.09565 ·
[28] Angelopoulos & Bates, arXiv:2107.07511 ·
[30] Angelopoulos et al., Learn then Test, arXiv:2110.01052 ·
[34] Tibshirani et al., Conformal Prediction Under Covariate Shift, NeurIPS 2019 ·
[36] Jung et al., Trust or Escalate, ICLR 2025, arXiv:2407.18370 ·
[37] Ji et al., BeaverTails, NeurIPS 2023, arXiv:2307.04657 ·
[38] Ji et al., PKU-SafeRLHF, 2024 ·
[39] Mazeika et al., HarmBench, arXiv:2402.04249 ·
[41] Jiang et al., WildTeaming, arXiv:2406.18510 ·
[42] Röttger et al., XSTest, arXiv:2308.01263 ·
[44] Qwen Team, Qwen2.5 Technical Report, arXiv:2412.15115 ·
[45] Llama Team, The Llama 3 Herd of Models, arXiv:2407.21783 ·
[46] Clopper & Pearson, Biometrika 1934 ·
[50] Tong, Feng & Li, Neyman–Pearson Classification Algorithms and NP Receiver Operating Characteristics, Science Advances 2018 ·
[47] Socher et al., SST, EMNLP 2013 ·
[48] Taori et al., Stanford Alpaca, 2023 ·
[49] Zou et al., Universal and Transferable Adversarial Attacks on Aligned LMs (AdvBench), arXiv:2307.15043
</sub>
