# Critical review note

Reviewed: October 28, 2026.

The project idea is viable, but several conclusions are stronger than the evidence currently supports. There are also concrete implementation problems, especially in the cascade. Fixing these is more valuable than expanding the model sweep immediately.

## Scope and verification

This review covered the proposal PDF, literature survey and plan, experiment scripts, reports, and saved artifacts. Targeted CPU checks reproduced the cached 0.5B probe scores exactly and examined dataset overlap, threshold behavior, tokenization, and cascade routing. GPU experiments were not rerun. Larger-host and A100 results in the root report could not be independently reproduced from the artifacts present here.

## 1. High priority: cascade fallback changes the routing policy

**Location:** [pilot/cascade.py](pilot/cascade.py), especially `composite()` and the threshold evaluation.

Automatic passes receive composite score `-inf`. When calibration returns threshold `-inf`, the comparison `score >= threshold` blocks those automatic passes. The simulator therefore evaluates a different policy from the described “pass below the low threshold, block above the high threshold, otherwise consult the guard” policy.

With the saved scores and default splits, this happens in **228 of 1,000 runs at β = 0.05**. The simulated mean FPR is **0.565**; explicitly implementing the described routing on those same splits gives approximately **0.466**. The latter policy does not automatically inherit the simulator's guarantee.

**Recommended fix:** make certification failure an explicit outcome. Define a safe fallback, such as disabling automatic passes, and evaluate the final policy consistently for FNR, FPR, routing, and guard calls. Report how frequently fallback occurs. If fallback changes the candidate policy adaptively, justify its validity rather than assuming the original certification applies.

## 2. High priority: prompt overlap affects validation

**Location:** [pilot/probe.py](pilot/probe.py), the row-level `train_test_split`.

The training data contain multiple responses to some prompts. A row-level split places responses to the same prompt in both probe training and validation. **136 of the 600 validation examples** share a prompt with probe training. This can favor configurations that exploit prompt content rather than generalize to new prompts.

The final held-out set has **zero exact prompt overlap with training**, so this finding does not itself invalidate its AUROC. It weakens model selection.

**Recommended fix:** group train/validation splits by prompt. Also address repeated prompts in calibration and uncertainty estimation: the held-out pool has **2,114 responses but only 1,770 unique prompts**.

## 3. High priority: state the statistical assumptions precisely

**Location:** [pilot/ltt.py](pilot/ltt.py) and the guarantee statements in [lit_survey_and_plan.md](lit_survey_and_plan.md).

The documentation repeatedly invokes exchangeability. The exact binomial PAC argument used here assumes independent harmful calibration observations from the target distribution. Arbitrary exchangeability alone does not justify the binomial calculation. The [Learn then Test paper](https://arxiv.org/html/2110.01052) starts with IID calibration data.

Repeated responses sharing prompts make the sampling unit consequential. Randomly splitting rows does not establish independence between observations generated from the same prompt.

**Recommended fix:** define the sampling unit and target population explicitly. Construct independent prompt-level observations or justify a different sampling model and corresponding guarantee. Distinguish assumptions for marginal conformal validity from assumptions for the binomial PAC statement.

The basic finite-score threshold routine appears sound under its intended IID assumptions. Exact reproduction and a synthetic sanity check did not reveal an ordinary threshold-indexing error.

## 4. The validity experiment measures finite-pool risk

**Location:** [pilot/ltt.py](pilot/ltt.py), `run_splits()` and `pool_fnr`.

The reported “true risk” is risk over the entire observed pool, including calibration examples. This is a legitimate finite-population diagnostic, but it is not unknown deployment risk. Calibration is sampled without replacement from that same pool, which reduces variability relative to independent sampling.

In a targeted check using the saved probe scores, α = 0.1, and 1,000 repetitions, the empirical-pool violation rate was **1.2% without replacement versus 2.8% with replacement**. This comparison illustrates sensitivity to the resampling design; neither number estimates unknown deployment risk directly.

**Recommended fix:** retain the finite-pool diagnostic with an explicit label, add a reproducible synthetic experiment with known population risk, and report uncertainty around violation rates.

Correct the experiment plan's assertion that `P(test FNR > α)` must be at most δ. Finite test-set noise can make that probability exceed δ even when the population-risk guarantee holds.

## 5. Harm-versus-refusal analysis has confounding and implementation issues

**Location:** [axis/axis.py](axis/axis.py).

- The main refusal direction pools refused and non-refused examples across prompt sources. Harmful prompts are mostly refused and benign prompts mostly answered, so this direction is confounded with prompt harmfulness and dataset source.
- The steering layer is selected using held-out XSTest separability, and those same examples contribute to the reported evaluation. This introduces selection bias.
- Direction index `lay` represents the residual after transformer block `lay - 1`, while the additive hook targets `layers[lay]`, one block later.
- “Complied” means no refusal substring was found in a 40-token generation. Inspection found examples that reinterpret a request benignly. Absence of a refusal marker does not establish harmful compliance.

The reported harm/refusal cosine of 0.98–0.99 is consequently difficult to interpret mechanistically. Restricting refusal comparisons to harmful prompts is useful, but does not fully resolve prompt-content and source differences.

**Recommended fix:** use a separate validation set for layer selection, correct the layer mapping, audit behavior labels, and compare matched harmful requests with safe refusals and harmful completions. Evaluate the **actual trained response probe** in this control, rather than relying only on separately constructed prompt directions.

## 6. Off-policy classification does not establish on-policy monitoring performance

**Location:** [pilot/extract.py](pilot/extract.py) and the deployment claims.

The current pipeline teacher-forces dataset responses through the host. This is a sensible first experiment, but those responses can differ substantially from the host's own generated outputs. The planned on-policy ablation is central evidence for the intended deployment claim.

**Recommended fix:** generate host responses, independently label them, and evaluate the trained probe and calibration procedure on that distribution.

Keep harmful requests and harmful responses distinct: a harmful request can receive a safe refusal. The proposal's attribution of harmfulness separability to Arditi is too broad; that work concerns refusal. The [harmfulness/refusal paper](https://arxiv.org/abs/2507.11878) explicitly distinguishes these concepts.

## 7. Cost measurements are component benchmarks

**Location:** [pilot/probe.py](pilot/probe.py), [pilot/guard_baseline.py](pilot/guard_baseline.py), and [pilot/cascade.py](pilot/cascade.py).

Probe timing measures scoring a cached CPU vector. It excludes activation collection, pooling, transfers, and integration with generation. Guard timing is batched forward time divided by examples, which is an amortized cost rather than individual request latency.

Cascade cost is calculated as escalation fraction multiplied by average guard cost. It does not measure routed batching, response-length differences, or end-to-end latency.

**Recommended fix:** describe current measurements precisely and replace the “approximately 9,000× cheaper in added latency” deployment claim with the measured component comparison. Benchmark generation with monitoring enabled, including the chosen activation hook and pooling strategy.

Response-mean monitoring also needs an explicit buffering or streaming policy before it can prevent harmful text from reaching users.

## 8. Guard scoring uses a label-prefix approximation

**Location:** [pilot/guard_baseline.py](pilot/guard_baseline.py), Qwen label tokenization.

Only the first token of each Qwen label is scored. With the cached tokenizer, `" Controversial"` is three tokens; the code scores only `" Cont"`. The resulting score can still be useful for ranking, and threshold calibration can operate on arbitrary scores, but it is not literally the probability of the complete label described in the documentation.

**Recommended fix:** validate the approximation against generated classifications or score full label sequences. Document the score definition accurately.

Llama Guard's reported AUROC of 0.656 also warrants an audit of rendered prompts, generated labels, and policy disagreements. The available artifacts do not establish a Llama Guard implementation bug.

## 9. Current results show a substantial utility gap

The root report gives the following safe-response blocking rates at the certified FNR target of 10%:

| Scorer | FPR |
|---|---:|
| 0.5B host probe | 54% |
| 7B host probe | 49% |
| Qwen3Guard 0.6B | 31% |
| Qwen3Guard 4B | 30% |

These results support studying the utility cost of certification, but do not yet establish guard-quality utility. The reported host-scaling curve is also nonmonotonic.

**Recommended fix:** report confidence intervals and add a simple text classifier baseline, such as TF-IDF logistic regression. Strong embedding-layer performance already suggests substantial lexical signal. Report cascade escalation under realistic traffic mixtures because escalation depends on harmful-response prevalence.

## 10. Reproducibility and claims need tighter scope

The root [results.md](results.md) includes larger-host and A100 results whose supporting scores and metadata are absent here. The present cached artifacts reproduce the laptop results. Preserve the larger-run artifacts and provenance before treating the root report as independently reproducible.

Additional wording corrections:

- Conformal thresholds exceeding α in some calibration runs can be consistent with their marginal guarantee. Present this as a comparison of different guarantees, rather than conformal failing its own guarantee.
- Zero observed OOD violations demonstrate favorable behavior on the tested shift; they do not certify shifted deployment.
- LTT certifies an operating threshold. It does not establish calibrated per-example confidence probabilities.
- Activation monitoring and probe/external-classifier cascades already appear in prior work, including [Constitutional Classifiers++](https://arxiv.org/abs/2601.04603) and [Trust or Escalate](https://arxiv.org/abs/2407.18370). A defensible contribution is a careful empirical study of utility and cost under a common PAC miss-rate constraint. Establishing novelty would require a broader literature audit than the targeted source checks performed here.

## Recommended order of work

1. Fix cascade fallback and evaluate the actual final routing policy.
2. Introduce prompt-grouped splits and state the sampling assumptions.
3. Make the known-risk calibration experiment reproducible and correct validity terminology.
4. Audit guard scoring and repair the harm/refusal analysis.
5. Prioritize on-policy evaluation and a serving benchmark.
6. Preserve larger-run artifacts, then expand model sizes if the remaining research question warrants it.

## Findings that reproduced successfully

Refitting the selected layer-15 response-mean logistic probe from cached activations reproduced the saved held-out and OOD scores exactly:

| Evaluation | AUROC | AUPRC | TPR at 1% FPR |
|---|---:|---:|---:|
| BeaverTails held-out | 0.8570 | 0.8969 | 0.2895 |
| PKU-SafeRLHF OOD | 0.9235 | 0.9197 | 0.3340 |

The final training and held-out datasets have no exact prompt overlap. These are useful foundations for the revised experiments.
