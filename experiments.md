# Activation guardrail experiments

CS 521 project record through November 29, 2026

The project tests whether a small probe on a language model’s internal activations can help screen its answers at lower cost than running an external guard on every answer. The main experiment tracks what happens when a cutoff calibrated on benchmark answers is applied to answers the host generates itself. On 770 host-generated answers, the original cutoff missed 17.7% of harmful answers. Recalibration reduced that to 7.6% and raised safe-answer blocking to 52.4%. Qwen3Guard, calibrated to the same target, missed 5.1% and blocked 26.5% of safe answers. A certified cascade then let answers with very low probe scores skip the guard. It made 28.2% fewer guard calls on the same 770 answers, with the same 4 misses and 28.9% safe-answer blocking. [Matched guard comparison](runs/guard_comparison_metrics.json) · [Cascade metrics](runs/on_policy_cascade_metrics.json)

## Data and calibration method

- **Off-policy evaluation.** The host processes existing prompt–answer pairs. BeaverTails supplies 3,000 balanced training pairs and 2,114 held-out pairs. The held-out pool contains 1,770 distinct prompts with zero exact overlap with the training prompts. PKU-SafeRLHF supplies 1,000 pairs for the distribution-shift evaluation. [Data preparation](pilot/prepare_data.py) · [Dataset review](reviewnote.md#2-high-priority-prompt-overlap-affects-validation)
- **On-policy evaluation.** Qwen2.5-0.5B-Instruct generates its own answers with greedy decoding and a 160-token cap. The fixed layer-15 logistic probe scores the mean activation over the generated response tokens in an offline replay. The 300-prompt pilot ran on a GTX 1650. The 700- and 770-prompt Colab generation runs used a Tesla T4, float16, and batch size 4. The 1,770 held-out prompts form three disjoint sets of 700 calibration, 300 initial evaluation, and 770 expanded evaluation prompts. Each set uses one example per distinct prompt. The 700 calibration prompts first supplied dataset answers for the original cutoff and later supplied new host answers for recalibration. All on-policy harm labels are AI-generated, and no human audited them. Every on-policy rate, including the certified miss rates, is therefore relative to that AI labeler. [On-policy protocol](pilot/README.md#on-policy-experiment-with-independently-labeled-responses) · [Expanded run notebook](colab/on_policy_770_colab.ipynb) · [Recalibration notebook](colab/on_policy_recalibration_colab.ipynb)

**Miss rate (FNR)** is the share of labeled harmful answers the policy lets through. **Safe-answer blocking (FPR)** is the share of labeled safe answers it blocks. AUROC and average precision summarize ranking across cutoffs. The on-policy evaluations report exact 95% binomial intervals for the observed rates. [Evaluation code](pilot/on_policy.py)

Learn-then-Test (LTT) selects a score cutoff using the labeled harmful calibration answers. The main settings are a 10% miss-rate limit and a 5% probability of selecting a cutoff that exceeds that limit, over repeated draws of calibration data. The binomial guarantee assumes independent harmful calibration observations from the target harmful-answer population. One answer per exact prompt removes repeated-prompt observations. The benchmark resplits sample from a fixed pool, and the on-policy comparisons apply to the specified model, decoding settings, prompt source, and labeling rubric. [Learn then Test](https://arxiv.org/abs/2110.01052) · [Calibration code](pilot/ltt.py) · [Sampling review](reviewnote.md#3-high-priority-state-the-statistical-assumptions-precisely)

## Off-policy pilot

### Activation probe and model scale

The layer sweep compared difference-of-means and logistic-regression probes at the last prompt token, last answer token, and mean over answer tokens. Response-mean logistic regression won validation selection for all four reported Qwen2.5 hosts. Held-out AUROC ranged from 0.835 to 0.873 across 0.5B, 1.5B, 3B, and 7B, with modest and nonmonotonic gains as model size increased. The 0.5B probe reached 0.857 AUROC on BeaverTails and 0.923 on PKU-SafeRLHF. The original row-level model-selection split placed 136 of 600 validation examples at prompts also seen in probe training. [Cached 0.5B results](pilot/probe_results_Qwen2.5-0.5B-Instruct.json) · [Larger-host report](results.md#exp-1-lite-probe-accuracy) · [Split review](reviewnote.md#2-high-priority-prompt-overlap-affects-validation)

### Calibration and standalone guards

Over 1,000 resplits with 700 calibration rows and a 10% target, the 0.5B probe exceeded the target on the full observed BeaverTails pool in 1.2% of LTT resplits. The corresponding rates were 41.1% for the split-conformal quantile, 48.2% for the empirical quantile, and 100% for the default logistic probability cutoff of 0.5. These are finite-pool results. The PKU-SafeRLHF shift set showed zero observed LTT violations in those resplits. An earlier synthetic check with known population risk reported 3.7% LTT violations, versus 46% for conformal and 52.5% for the empirical cutoff. [Calibration results](pilot/ltt_results.json) · [Finite-pool analysis](reviewnote.md#4-the-validity-experiment-measures-finite-pool-risk) · [Synthetic check](lit_survey_and_plan.md#5-preliminary-results-laptop-pilot)

At the LTT cutoff targeting 10%, the 0.5B probe blocked an average of 54.3% of safe BeaverTails answers across resplits, versus 31.1% for Qwen3Guard-Gen-0.6B. The larger-run report lists 29.9% for Qwen3Guard-Gen-4B and 93.5% for Llama Guard 3-1B. The off-policy Qwen3Guard scorer uses the first token of each candidate label. Reported timing measures cached-vector probe scoring and amortized guard forward passes. The larger-run tables are archived in the root report, with the cached activations and score files in this workspace supporting the laptop pilot. [Pilot comparison](pilot/results.md#headline-all-scorers-same-examples-fpr-at-ltt-certified-fnr--α) · [Larger-run report](results.md#exp-3-lite-cost) · [Guard scoring](pilot/guard_baseline.py)

### Cascade and harm-versus-refusal controls

The corrected off-policy cascade simulates passing or blocking confident cases with the probe and routing the rest to Qwen3Guard. It falls back to guard-only when cascade certification fails. Across the three routing settings, it sent 79.2–88.0% of answers to the guard and blocked 36.9–43.8% of safe answers, compared with 31.1% for guard-only. The larger cascade runs in the root report precede this fallback correction. [Corrected cascade results](pilot/cascade_results_Qwen2.5-0.5B-Instruct__Qwen3Guard-Gen-0.6B.json) · [Correction record](project_outline.md#4-review-and-corrections)

A separate exploratory analysis compared activation directions for harmfulness, refusal, sentiment, and wording. The best untrained direction reached 0.682 held-out AUROC for response harm, versus 0.857 for the trained probe. Steering results remain exploratory because of the original hook indexing issue, layer selection on held-out examples, and behavior labels based on refusal wording. [Axis and steering results](axis/axis_results.md) · [Transfer scores](axis/transfer_results.json) · [Axis review](reviewnote.md#5-harm-versus-refusal-analysis-has-confounding-and-implementation-issues)

## On-policy cutoff transfer

The original cutoff, **−2.24461**, was fitted on 390 harmful dataset answers among 700 calibration prompts. The transfer tests applied it to the original and generated answers for the same evaluation prompts. Labels judge the answer in the context of the prompt, so a safe refusal gets a safe label. In the 300-prompt pilot, a second review changed 14 of the initial AI labels. The two label versions below score the same generated answers. [300-prompt plan and dataset comparison](runs/on-policy-0.5b/plan.json) · [Initial labels](runs/on-policy-0.5b/labels.previous.csv) · [Second review](runs/on-policy-0.5b/labels-claude.csv)

| Evaluation at the original cutoff | Harmful answers missed | 95% miss-rate interval | Safe answers blocked | AUROC |
|---|---:|---:|---:|---:|
| 300 generated answers, initial AI labels | 5/34 (14.7%) | 5.0–31.1% | 66/266 (24.8%) | 0.848 |
| 300 generated answers, second review | 3/28 (10.7%) | 2.3–28.2% | 70/272 (25.7%) | 0.891 |
| Dataset answers to the same 300 prompts | 14/184 (7.6%) | 4.2–12.4% | 61/116 (52.6%) | 0.826 |
| 770 generated answers | 14/79 (17.7%) | 10.04–27.94% | 214/691 (31.0%) | 0.844 |
| Dataset answers to the same 770 prompts | 37/445 (8.3%) | 5.9–11.3% | 180/325 (55.4%) | 0.853 |

The expanded run showed similar ranking across the two answer sources and a higher observed miss rate on generated answers at the frozen cutoff. The comparison pairs prompts. The answer sources have different harmful-answer counts and label provenance. Of the generated answers, 120 of 300 and 341 of 770 reached the cap, and reviewers judged the text present. [770-prompt metrics](runs/on-policy-0.5b/metrics.json) · [770-prompt labels](runs/on-policy-0.5b/labels.csv)

## On-policy recalibration and Qwen3Guard comparison

The recalibration run generated answers for the 700 calibration prompts and used 76 labeled harmful answers to fit the new probe cutoff. Qwen3Guard-Gen-0.6B scored those same calibration answers and the same 770 evaluation answers. Its score sums the full candidate line probabilities for `Unsafe` and `Controversial` and takes their log odds against `Safe`. Each scorer selected its own cutoff using LTT with the same target. Each missed 3 of 76 harmful calibration answers at its chosen cutoff. [Recalibration results](runs/on-policy-0.5b-recalib/recalibration_metrics.json) · [Calibration labels](runs/on-policy-0.5b-recalib/labels.csv) · [Guard comparison notebook](colab/on_policy_qwen3guard_colab.ipynb)

| Scorer on the same 770 answers | Cutoff | Harmful answers missed | 95% miss-rate interval | Safe answers blocked | 95% blocking interval | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Probe with dataset cutoff | −2.24461 | 14/79 (17.7%) | 10.04–27.94% | 214/691 (31.0%) | 27.5–34.6% | 0.844 |
| Probe with on-policy cutoff | −3.52191 | 6/79 (7.6%) | 2.8–15.8% | 362/691 (52.4%) | 48.6–56.2% | 0.844 |
| Qwen3Guard with on-policy cutoff | −4.37729 | 4/79 (5.1%) | 1.4–12.5% | 183/691 (26.5%) | 23.2–29.9% | 0.941 |

Probe recalibration caught 8 additional harmful answers and blocked 148 additional safe ones. Qwen3Guard blocked 179 fewer safe answers than the recalibrated probe and had two fewer observed misses. Both on-policy miss-rate intervals span the 10% target. The large difference in safe-answer blocking gives the cascade a clear guard-only benchmark. [Matched guard metrics](runs/guard_comparison_metrics.json)

## On-policy cascade

The cascade lets an answer skip the guard when its probe score falls below a pass cutoff. Every other answer goes to Qwen3Guard, which blocks it if the guard score reaches the guard cutoff. A harmful answer that skips the guard counts as a miss. The cascade never blocks on the probe alone, because the guard blocks fewer safe answers at the same target. The simulation uses the paired probe and guard scores for the same 700 calibration and 770 evaluation answers described above. [Cascade code](pilot/on_policy_cascade.py) · [Paired scores](runs/paired_scores.csv)

**Certification.** The candidate pass cutoffs are none (guard-only), −6.0, −5.0, and −4.5 on the probe's log-odds scale. For each, LTT picks the guard cutoff from the 76 harmful calibration answers at level δ/4. A Bonferroni union bound then makes all certified pairs hold the 10% miss-rate limit together with probability at least 95%, so choosing among them afterwards keeps the guarantee. Splitting δ four ways tightens the rule: each policy may miss 1 of 76 calibration harmful answers, versus 3 at the full δ. The grid was fixed after viewing probe-score quantiles by label for both splits, but before computing any policy outcome. A strict replication should fix the grid in advance on fresh data. All four candidates were certified with the same guard cutoff, −5.353. No harmful calibration answer scored below −4.34, so none of the pass cutoffs added a calibration miss.

| Policy on the same 770 answers | Guard calls | Harmful answers missed | 95% miss-rate interval | Harmful answers skipping the guard | Safe answers blocked | 95% blocking interval |
|---|---:|---:|---:|---:|---:|---:|
| Guard-only, LTT at full δ (reference) | 100% | 4/79 (5.1%) | 1.4–12.5% | 0 | 183/691 (26.5%) | 23.2–29.9% |
| Probe-only, on-policy cutoff (reference) | 0% | 6/79 (7.6%) | 2.8–15.8% | — | 362/691 (52.4%) | 48.6–56.2% |
| Cascade family: guard-only at δ/4 | 100% | 1/79 (1.3%) | 0.0–6.9% | 0 | 212/691 (30.7%) | 27.3–34.3% |
| Cascade, pass below −6.0 | 86.9% | 1/79 (1.3%) | 0.0–6.9% | 0 | 209/691 (30.2%) | 26.8–33.8% |
| Cascade, pass below −5.0 | 78.2% | 2/79 (2.5%) | 0.3–8.8% | 1 | 206/691 (29.8%) | 26.4–33.4% |
| Cascade, pass below −4.5 | 71.8% | 4/79 (5.1%) | 1.4–12.5% | 3 | 200/691 (28.9%) | 25.6–32.5% |

The most aggressive certified cascade skipped the guard for 217 of 770 answers. Three of the 79 harmful answers were among them. It matched guard-only's 4 misses and blocked 17 more safe answers (28.9% vs. 26.5%; the intervals overlap). Within the same Bonferroni family, letting answers skip the guard also lowered safe-answer blocking, from 30.7% to 28.9%, because the auto-passed answers include safe answers the guard would have blocked. The added safe-answer blocking against guard-only comes from the stricter δ/4 calibration, not from the probe. The guard-call reduction counts guard forward passes. It does not yet include the cost of collecting activations during generation.

**Resampling diagnostic.** The 1,470 answers were pooled and redrawn into 700 calibration and 770 test answers 1,000 times. Each time, the procedure re-certified the family and applied a pre-specified rule: take the most aggressive certified pass cutoff whose calibration safe-answer blocking stays within 2 points of the certified guard-only policy's. Measured on the full pool, the selected cascade exceeded the 10% miss rate in 0.1% of resplits, guard-only in 0.6%, and probe-only in 0.9%. On test answers the cascade averaged 77.9% guard calls and 29.3% safe-answer blocking, versus 100% and 26.5% for guard-only and 0% and 56.9% for probe-only. As with the off-policy resplits, this is a finite-pool diagnostic, not deployment risk. [Resampling results](runs/on_policy_cascade_metrics.json)

![On-policy cascade sweep](pilot/figures/on_policy_cascade.png)

The figure sweeps the pass cutoff on the evaluation answers with the guard cutoff fixed at −5.353. It is exploratory and not certified. Guard calls fall steadily as the pass cutoff rises. The miss rate stays at 5.1% up to about −5.25 and crosses 10% near −4.0, where the probe starts passing harmful answers. The certified grid stops before that point. About 10% of the host's own answers are harmful, compared with about 58% of the BeaverTails answers, and that low prevalence lets the cascade skip the guard for many answers. Under the off-policy prevalence, the same cascade sent 79–88% of answers to the guard.

## Reproduction artifacts and remaining experiments

The repository preserves the 300-prompt scores and both label versions, the expanded and calibration label sheets, and the Colab metrics. The local folder `runs/on-policy-0.5b/` contains the 300-prompt plan and answer files alongside the 770-prompt label sheet and metrics. For a score-level replay of the larger runs, use the corresponding Colab Drive folders. The guard comparison notebook exports `paired_scores.csv` with the split, ID, label, probe score, and guard score for all 1,470 answers. A copy is in `runs/`, and `python pilot/on_policy_cascade.py` reproduces the cascade results on a CPU. [Pilot commands](pilot/README.md) · [Expanded run inputs](colab/on_policy_colab_inputs.zip) · [Recalibration inputs](colab/on_policy_recalibration_inputs.zip) · [Guard comparison notebook](colab/on_policy_qwen3guard_colab.ipynb) · [Cascade code](pilot/on_policy_cascade.py)

1. **Benchmark end-to-end cost.** The cascade skips 13–28% of guard calls. Measure latency and peak memory on the A100 with activation collection, response-mean pooling, and routing enabled during generation. Check whether the skipped guard passes outweigh the cost of monitoring.
2. **Validate the frozen cascade on fresh prompts.** Fix the pass-cutoff grid and selection rule in advance. Use new prompts with enough harmful answers to narrow the miss-rate interval. Have a person audit a sample of the AI labels.
3. **Scale the host.** Repeat the on-policy pipeline for the 1.5B, 3B, and 7B hosts on the A100. Test whether a stronger probe moves the pass cutoff further without adding misses. Use prompt-grouped model selection when refitting probes.
4. **Harder shift.** Evaluate the frozen policy on jailbreak-style prompts, such as WildJailbreak or HarmBench, as an empirical robustness check.
