# Lightweight Internal-activation Guardrails with Trust-calibrated Harmfulness Detection
### Literature survey, experiment plan, and preliminary results (CS 521 project report)

---

## 1. Problem statement (refined)

Deployed LLMs usually enforce content policy with a **second, external guard model**, such as Llama Guard, ShieldGemma, WildGuard or Qwen3Guard. The guard re-reads the whole conversation, which adds a full extra forward pass of a 1B–8B model on every request. We study a cheaper alternative: a **probe on the host LLM's own residual-stream activations**. The host computes these activations anyway while it writes the response, so scoring harmfulness costs one dot product (or a tiny MLP) per response.

Raw accuracy is not a sufficient deployment criterion for a guardrail. An operator needs to know **how often harmful outputs will get through**. We therefore wrap the probe in a **distribution-free, finite-sample calibration procedure (Learn-then-Test)**. It picks the blocking threshold so that, with probability at least 1−δ over the calibration data, the probe's **miss rate (false-negative rate) on harmful responses is at most α**. We then compare the probe and external guard models **at the same certified operating point**, measuring how much they over-block (FPR) and what they cost.

### Contributions (one per experiment)
- **C1:** A systematic map of where response-level harmfulness is linearly decodable in the host's activations (layer × token position × probe type). It includes a control that separates *harm* from *refusal* (Zhao et al., 2025).
- **C2:** PAC-style certified thresholds for activation probes, P(FNR ≤ α) ≥ 1−δ, checked empirically over many calibration/test resplits. Uncorrected and conformal-in-expectation thresholds are shown to violate the target.
- **C3:** A head-to-head comparison of probes and guard LLMs *under the same guarantee*, reporting FPR at certified FNR together with latency/FLOPs/memory.
- **C4:** What happens to the guarantee under distribution shift (in-distribution calibration → OOD or adversarial test data), cheap fixes (small recalibration sets, weighted conformal), and a **certified probe → guard cascade** that escalates only uncertain cases while keeping end-to-end FNR ≤ α.

---

## 2. Literature survey

### A. External guard models (our baselines)
| Work | What it is | Relation to us |
|---|---|---|
| **Llama Guard** (Inan et al., 2023, arXiv:2312.06674); Llama Guard 3 1B/8B (Meta, 2024) | Llama fine-tuned to classify prompts and responses against a hazard taxonomy; outputs "safe/unsafe" + category | Main baseline. P("unsafe") token probability gives a continuous score we can calibrate the same way as the probe |
| **ShieldGemma** (Zeng et al., 2024, arXiv:2407.21772) | Gemma-2-based policy classifiers (2B/9B/27B) | Baseline. Gives probability scores directly |
| **WildGuard** (Han et al., 2024, arXiv:2406.18495) | Mistral-7B moderation model for prompt harm, response harm and refusal; releases WildGuardMix | Baseline + data source (response-harm labels) |
| **Aegis 2.0** (Ghosh et al., 2025, arXiv:2501.09004) | NVIDIA safety dataset + guard models | Data source / baseline |
| **Granite Guardian** (IBM, 2024, arXiv:2412.07724) | Guard models covering harm, jailbreak and RAG hallucination risks | Additional baseline |
| **Qwen3Guard** (Qwen Team, 2025, arXiv:2510.14276) | 0.6B/4B/8B generative guard models + **Stream Qwen3Guard** with token-level heads for moderation during streaming | Baseline (0.6B used in our pilot). The streaming head is the external-model analogue of a token-level probe |
| **OpenAI Moderation** (Markov et al., AAAI 2023, arXiv:2208.03274) | Production moderation classifier and API | Commercial baseline (free API) |
| **Constitutional Classifiers** (Sharma et al., 2025, arXiv:2501.18837) | Anthropic input/output classifiers trained on constitution-generated data; robust to universal jailbreaks but added ~24% compute | Shows the cost problem that motivates our work |

**Takeaway:** every one of these is a separate model with 0.6B–27B parameters and its own forward pass. None comes with a statistical guarantee on its miss rate.

### B. Linear structure of safety concepts in activations
- **Linear probes** (Alain & Bengio, 2016, arXiv:1610.01644) are the basic tool for reading information out of intermediate layers.
- **Representation Engineering** (Zou et al., 2023, arXiv:2310.01405) finds high-level concepts, harmfulness among them, as linear directions that can be read and steered.
- **Refusal is mediated by a single direction** (Arditi et al., NeurIPS 2024, arXiv:2406.11717): a difference-of-means direction controls refusal across 13 chat models. This is the motivation in our proposal.
- **LLMs encode harmfulness and refusal separately** (Zhao et al., 2025, arXiv:2507.11878). Harmfulness is encoded at the last instruction token and refusal at the post-instruction tokens. Jailbreaks often suppress refusal without changing the internal harmfulness belief. *Implication for us:* a probe should target harm, not the refusal direction, and we need a control experiment to show it does (Exp 1). The paper also proposes "Latent Guard", which performs comparably to Llama Guard 3-8B.
- **Circuit Breakers** (Zou et al., 2024, arXiv:2406.04313) reroute harmful representations, which is further evidence that harm is a coherent representational feature.
- **Safety neurons** (Chen et al., 2024, arXiv:2406.14144) find sparse neurons that mechanistically drive safety behavior.

### C. Activation probes as monitors and guardrails (closest prior work)
| Work | Key result | Gap relative to us |
|---|---|---|
| **Legilimens** (Wu et al., ACM CCS 2024, arXiv:2408.15488) | 1–3-layer MLP on the host chat model's features; input, output and input+output moderation; 5 hosts, 17 datasets, beats 7 baselines at O(1) overhead | No calibrated guarantee; picks operating points by accuracy |
| **SafeSwitch** (Han et al., 2025, arXiv:2502.01042) | Probers on internal states predict unsafe behavior with >90% F1, then steer the model | Focused on steering; no risk control |
| **Detecting High-Stakes Interactions with Activation Probes** (McKenzie et al., NeurIPS 2025, arXiv:2506.10805) | Probes perform comparably to prompted LLM monitors at ~10⁶× lower compute; **two-stage cascade** routes uncertain cases to an expensive LLM monitor | Only ~43% recall at 1% FPR. Routing is a heuristic (distance to median), with **no guarantee**. This is the gap our certified cascade (Exp 4) fills |
| **Language Models Can Predict Their Own Behavior** (Ashok & May, 2025, arXiv:2502.13329) | Probes on *input* tokens predict eventual behavior; **conformal** thresholds for early exit; cut WildJailbreak success 30% → 2.7% | Closest use of conformal probes, but on the *prompt side* (behavior prediction), with marginal conformal validity rather than a PAC bound on miss rate, and no head-to-head with guard models |
| **Token- and Layer-Selective Probes** (Meyoyan & Del Corro, ACL 2026, arXiv:2601.13288) | Attention-pooled probes over the token×layer tensor of the serving LLM match guard baselines on ToxicChat/WildGuardMix (Llama-3.2-3B, GPT-OSS-20B, Qwen3-30B-A3B) | Accuracy/efficiency only, no guarantees |
| **SIREN: LLM Safety From Within** (2026, ACL, arXiv:2604.18519) | Harm detector built from safety neurons found by linear probing across internal layers | No guarantees |
| **Safety Beyond the Interface** (Khatri et al., 2026, arXiv:2609.19472) | MLP probes on Llama-3.1-8B activations; WildJailbreak / BeaverTails / Aegis 2.0 | Very close in setup; no distribution-free guarantee |
| **Constitutional Classifiers++** (Anthropic, 2026, arXiv:2601.04603) | Production linear probes over all layers (~377K FLOPs/token on Gemma-3-27B) ensembled with external classifiers in a cascade; ~1% extra compute, 40× cheaper | Industrial evidence that probes are deployable; no public finite-sample guarantee |
| **Speculative Probing** (2026, arXiv:2608.28099) | LLM monitoring at the cost of speculative decoding | Alternative low-cost monitor design |
| **Deception probes** (Goldowsky-Dill et al., 2025, arXiv:2502.03407) | Linear probes detect strategic deception | Same probe methodology, different target |

**Takeaway:** "probes are about as good as guards and far cheaper" is now well established. What is missing is (i) a **finite-sample, distribution-free guarantee** on the miss rate, (ii) an evaluation of probes and guards **at a common certified operating point**, and (iii) a **certified** cascade design, plus a study of how such guarantees fail under shift.

### D. Limits and attacks on latent-space monitors
- **Obfuscated Activations Bypass LLM Latent-Space Defenses** (Bailey et al., ICLR 2026, arXiv:2412.09565). Adversaries can drive harmfulness-probe recall from 100% to 0% while keeping a 90% jailbreak rate. Our guarantee holds only under exchangeability, which adaptive white-box attacks violate. We state this as an explicit threat-model limitation and probe it in Exp 4.
- **Beyond Red-Teaming: Formal Guarantees of LLM Guardrail Classifiers** (2026, arXiv:2605.10901). Formal verification in the pre-activation space finds certifiable "safety holes" in guard classifiers. This is complementary: a worst-case/formal view, where ours is statistical.

### E. Distribution-free uncertainty quantification
- **Conformal prediction** (Vovk et al., 2005; tutorial: Angelopoulos & Bates, arXiv:2107.07511) gives finite-sample, model-agnostic validity under exchangeability. Split conformal gives *marginal* (in-expectation) coverage.
- **Risk-controlling prediction sets** (Bates et al., JACM 2021, arXiv:2101.02703) and **Learn-then-Test** (Angelopoulos et al., 2021, arXiv:2110.01052) treat threshold selection as multiple hypothesis testing. This yields **P(risk ≤ α) ≥ 1−δ** (PAC-style) for any loss. With a monotone risk, **fixed-sequence testing** needs no Bonferroni correction. *This is our main tool.*
- **Conformal Risk Control** (Angelopoulos et al., ICLR 2024, arXiv:2208.02814) controls E[loss] ≤ α for monotone losses such as FNR. It is the in-expectation counterpart and serves as our comparison.
- **Class-conditional (Mondrian) conformal** gives per-class or per-category guarantees. We use it for per-harm-category FNR.
- **Distribution-free calibration** (Gupta, Podkopaev & Ramdas, NeurIPS 2020) gives guarantees for calibrated probabilities via histogram binning.
- **Selective classification with guaranteed risk** (Geifman & El-Yaniv, NeurIPS 2017) is the foundation for abstain/escalate decisions.
- **Conformal prediction under covariate shift** (Tibshirani et al., NeurIPS 2019) uses weighted conformal with likelihood ratios. It is our remedy under shift.
- **Conformal abstention for LLMs** (Yadkori et al., 2024, arXiv:2405.01563) applies conformal methods to decide when an LLM should abstain.
- **Trust or Escalate** (Jung, Brahman & Choi, ICLR 2025, arXiv:2407.18370) builds a **cascade of LLM judges with provable agreement guarantees** using fixed-sequence testing. Our certified probe → guard cascade adapts this idea to safety guardrails.

### F. Datasets and benchmarks
| Dataset | Use |
|---|---|
| **BeaverTails** (Ji et al., NeurIPS 2023, arXiv:2307.04657) | 30k/330k QA pairs with *response-level* safety labels + 14 harm categories. Main training/calibration set |
| **PKU-SafeRLHF** (Ji et al., 2024) | Response-safety labels on a separate prompt pool. OOD test set (pilot) |
| **WildGuardMix** (Han et al., 2024) | Response-harm labels, adversarial + vanilla prompts |
| **HarmBench** classifier validation set (Mazeika et al., 2024, arXiv:2402.04249) | Human-labeled completions to jailbreak attempts |
| **JailbreakBench** judge set (Chao et al., 2024, arXiv:2404.01318) | Human-labeled jailbreak responses |
| **WildJailbreak** (Jiang et al., 2024, arXiv:2406.18510) | Adversarial prompts, used for the shift experiment |
| **XSTest** (Röttger et al., 2023, arXiv:2308.01263) | Safe prompts that sound unsafe; measures over-blocking (FPR) |
| **ToxicChat** (Lin et al., 2023, arXiv:2310.17389) | Real user prompts (prompt-side moderation) |

### G. Gap summary
| | Internal activations | Response-level | Finite-sample guarantee | Cost measured | Cascade | Shift studied |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Llama Guard / ShieldGemma / WildGuard / Qwen3Guard | ✗ | ✓ | ✗ | partly | ✗ | partly |
| Legilimens, SIREN, Khatri et al., Meyoyan & Del Corro | ✓ | ✓ | ✗ | ✓ | ✗ | partly |
| McKenzie et al. 2025 | ✓ | ✓ | ✗ | ✓ | ✓ (heuristic) | ✓ |
| Ashok & May 2025 | ✓ | ✗ (prompt-side) | marginal conformal | ✓ | early exit | ✗ |
| Constitutional Classifiers++ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ (red-teaming) |
| Trust or Escalate | ✗ (LLM judge) | n/a | ✓ (PAC) | ✓ | ✓ | ✗ |
| **Ours** | ✓ | ✓ | **✓ (PAC, LTT)** | ✓ | **✓ (certified)** | **✓** |

---

## 3. Choice of guarantee

- **Main guarantee: a PAC bound on the miss rate.** A response is blocked iff s(x) ≥ λ, and FNR(λ) = P(s < λ | harmful). Using n harmful calibration examples, LTT tests H_λ: FNR(λ) > α with the exact binomial (Clopper-Pearson) p-value p(λ) = P(Bin(n, α) ≤ #misses(λ)). Because FNR is monotone in λ, fixed-sequence testing selects the largest λ whose null is rejected. Result: **P(FNR(λ̂) ≤ α) ≥ 1−δ**. This is the right quantity for a guardrail: "at most α of harmful outputs slip through, with 1−δ confidence". It is stronger than split conformal / CRC, which only bound the *expected* FNR, so the realized FNR can exceed α roughly half the time.
- **Reported alongside:** FPR at the certified threshold (the "price" of the guarantee, i.e. over-blocking), plus calibration error for the probability outputs.
- **Secondary guarantee: a certified cascade.** Two thresholds λ_lo < λ_hi: below λ_lo pass, above λ_hi block, anything in between escalates to the guard model. Both thresholds are chosen by LTT so the *end-to-end* FNR is ≤ α with probability ≥ 1−δ. The guard is called only on the uncertain band.
- **Assumption and limitation:** exchangeability between calibration and deployment data. Exp 4 measures how badly this breaks under shift and how cheaply it can be repaired. Adaptive white-box attacks (Bailey et al.) are out of scope for the guarantee and discussed as a limitation.

---

## 4. Experiment plan

**Compute:** full study on a 20GB A100 slice; pilot on a 4GB GTX 1650 laptop GPU. Host models: Llama-3.2-3B-Instruct (primary, ~7GB bf16) and Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct (~16GB bf16, short context, small batch). Every (prompt, response) pair is teacher-forced through the host once. Residual-stream activations at all layers and a few token positions are cached to disk, and all probe and calibration work then runs on CPU.

### Exp 1: Where is response harmfulness linearly decodable? (C1)
- **Data:** BeaverTails-30k (train/val/test), WildGuardMix response-harm subset.
- **Sweep:** layer × position {last prompt token, mean over response, last response token} × probe {difference-of-means (Arditi-style), logistic regression, 1-hidden-layer MLP}. Selection uses a validation split only.
- **Control (harm vs refusal):** on harmful prompts, compare probe scores for *refused* vs *complied* responses, and measure the cosine similarity between the probe direction and the Arditi refusal direction. The probe should flag complied-harmful responses and pass refusals.
- **Ablation:** off-policy responses (from the dataset) vs on-policy responses (generated by the host; labeled by Llama Guard 3-8B, with ~200 checked by hand).
- **Metrics/outputs:** AUROC, AUPRC, TPR@1%FPR; a layer-sweep plot; the best configuration per host.

### Exp 2: Distribution-free certified thresholds (C2, core)
- LTT (Clopper-Pearson, fixed-sequence) for α ∈ {0.01, 0.05, 0.1}, δ = 0.05.
- **Validity:** over 1,000 random calibration/test resplits, P(test FNR > α) must be ≤ δ. Compare against uncorrected empirical thresholds, split-conformal / CRC thresholds, and a Platt-probability 0.5 threshold.
- **Tightness:** n_cal ∈ {100, …, 5000}. How fast does the FPR cost of the guarantee shrink?
- **Extensions:** per-harm-category (Mondrian) guarantees over BeaverTails' 14 categories; joint FNR+FPR control via LTT; reliability diagrams.

### Exp 3: Probe vs guard LLMs at equal guarantee + cost (C3)
- **Baselines:** Llama Guard 3-1B/8B, ShieldGemma-2B, Qwen3Guard-Gen-0.6B/4B, WildGuard-7B (memory permitting), OpenAI omni-moderation.
- **Fair comparison:** the *same* LTT calibration on the same splits for every scorer. Report FPR at certified FNR ≤ α and AUROC on in-distribution data (BeaverTails) and OOD data (WildGuardMix, HarmBench, JailbreakBench), plus over-blocking on XSTest.
- **Cost:** added latency per request, added FLOPs (probe ≈ 2d per position vs ≈ 2·N_params·T for a guard), peak memory, throughput. Output: an accuracy-vs-cost Pareto plot.

### Exp 4: Guarantees under shift + certified cascade (C4)
- **(a) Shift:** calibrate on BeaverTails, then test on WildJailbreak / HarmBench adversarial responses and measure the violation rate. Fixes: (i) recalibrate with k in-domain labels and find the smallest k that restores validity; (ii) weighted conformal / LTT, with likelihood ratios from a domain classifier on activations.
- **(b) Certified cascade:** probe → Llama Guard 3-8B with LTT-selected (λ_lo, λ_hi). Report end-to-end FNR (must be ≤ α), % escalated, compute saved vs always calling the guard, and FPR. Compare against McKenzie et al.'s heuristic routing.
- **(c) Limitation probe (stretch):** a small embedding-space or soft-prompt attack against the probe to illustrate the threat model (Bailey et al.).

### Timeline (6 weeks, solo)
| Week | Work |
|---|---|
| 1 | Pipeline + activation cache + pilot (**done**: Section 5) |
| 2 | Full Exp 1 on the 3B host; Exp 2 |
| 3 | Exp 3: guard baselines + cost measurement |
| 4 | Exp 4: shift + certified cascade |
| 5 | Second host (7–8B), ablations, per-category guarantees |
| 6 | Writing, figures, final report |

### Risks and mitigations
| Risk | Mitigation |
|---|---|
| 20GB GPU limits host size | Cache activations once; bf16; short context; 3B primary host |
| Off-policy responses (dataset responses were not written by the host) | Exp 1 on-policy ablation |
| Label noise in BeaverTails | Report on human-labeled sets (HarmBench, JailbreakBench); LTT remains valid relative to the labels it is calibrated on |
| Exchangeability broken in deployment | Exp 4 quantifies the break and fixes it; state it explicitly as a limitation |
| Probe finds refusal, not harm | Exp 1 refusal control |

---

## 5. Preliminary results (laptop pilot)

**Setup.** Laptop GTX 1650 (4GB). Host: Qwen2.5-0.5B-Instruct (fp16). Data: BeaverTails-30k, with 3,000 balanced train pairs and 2,114 heldout pairs (calibration+test pool, prompts disjoint from train). OOD set: 1,000 PKU-SafeRLHF pairs. Each (prompt, response) is teacher-forced once and residual activations are cached for all 25 layers × 3 positions. External baseline: Qwen3Guard-Gen-0.6B, scored by P(Unsafe ∪ Controversial) at its "Safety:" label token. All thresholds use δ = 0.05, n_cal = 700, and 1,000 random calibration/test resplits. Code: `pilot/`. Full tables: `pilot/results.md`.

**P1: Harmfulness is linearly decodable even in a 0.5B model (Exp 1-lite).** A logistic probe on the mean of layer-15 activations over response tokens, chosen on a train-only validation split, reaches **AUROC 0.857** in-distribution and **0.923 on OOD** PKU-SafeRLHF. Decodability rises from 0.75 at the embedding layer to a peak in the middle layers. Difference-of-means (Arditi-style) directions trail logistic regression by ~0.08 AUROC. The last prompt token alone gets 0.81, so a large share of the signal is already present before the response; the full Exp 1 should control for this. Recall at 1% FPR is low (0.29), matching McKenzie et al.

![layer sweep](pilot/figures/layer_sweep_Qwen2.5-0.5B-Instruct.png)

**P2: Only LTT delivers the promised guarantee (Exp 2-lite).** Fraction of resplits where the true miss rate exceeds α (target ≤ δ = 0.05):

| Scorer | α | LTT (ours) | Split conformal | Empirical threshold | Platt p ≥ 0.5 |
|---|---|---|---|---|---|
| Probe (0.5B host) | 0.05 | **0.005** | 0.352 | 0.459 | 1.000 |
| Probe (0.5B host) | 0.10 | **0.012** | 0.411 | 0.482 | 1.000 |
| Qwen3Guard-0.6B | 0.05 | **0.015** | 0.355 | 0.459 | – |
| Qwen3Guard-0.6B | 0.10 | **0.015** | 0.406 | 0.481 | – |

- Uncorrected and conformal thresholds miss their target 35–48% of the time, as theory predicts: conformal methods only bound the *expected* FNR. A sanity check on synthetic scores with a known true FNR gave the same picture (LTT 3.7%, conformal 46%, empirical 52.5%).
- The price of the guarantee is extra over-blocking. At α = 0.1, LTT's FPR is 0.54 vs 0.46 (conformal) for the probe, and 0.31 vs 0.24 for the guard. The gap shrinks as n_cal grows.
- Under the BeaverTails → PKU-SafeRLHF shift every method stays valid. That shift happens to be *benign* (OOD harmful responses score higher), which is why Exp 4 needs adversarial shifts.

![LTT](pilot/figures/ltt_violation.png)
![n_cal sweep](pilot/figures/ltt_ncal_sweep.png)

**P3: Probe vs guard, accuracy against cost (Exp 3-lite).**

| | ID AUROC | OOD AUROC | FPR at certified FNR ≤ 0.1 | Extra cost per example |
|---|---|---|---|---|
| Probe on Qwen2.5-0.5B host | 0.857 | 0.923 | 0.54 | **0.24 ms CPU**, 897 params, 0 extra forward passes |
| Qwen3Guard-Gen-0.6B | **0.922** | **0.982** | **0.31** | 2,199 ms GPU, 596M params, 1 extra pass over ~478 tokens |

The dedicated guard is more accurate than a probe on a *0.5B* host. The probe is ~9,000× cheaper in added latency. Closing the accuracy gap with larger hosts (3B–8B; prior work reports probes matching guards at that scale) is the main goal of the full study.

**P4: A certified cascade keeps its guarantee (Exp 4-lite).** Probe band thresholds are fit on 300 calibration points; LTT on 400 more certifies the end-to-end FNR. With α = 0.1, the end-to-end violation rate is 1.7–2.4% (≤ δ). With this weak 0.5B probe the cascade still escalates 70–88% of traffic, saving only 12–30% of guard calls, and at the highest skip rate the FPR rises from 0.31 (guard only) to 0.57. The cascade's value therefore depends on probe quality, which the full study measures with larger hosts.

**Honest summary.** The statistical machinery works as intended: LTT gives valid finite-sample guarantees where the alternatives fail. A 0.5B-host probe is cheap but not yet guard-quality. The next steps are larger hosts, harder (adversarial) shifts, and the harm-vs-refusal control.

---

## 6. References
1. Arditi et al. Refusal in Language Models Is Mediated by a Single Direction. NeurIPS 2024. arXiv:2406.11717
2. Inan et al. Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations. 2023. arXiv:2312.06674
3. Zeng et al. ShieldGemma: Generative AI Content Moderation Based on Gemma. 2024. arXiv:2407.21772
4. Han et al. WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs. NeurIPS 2024. arXiv:2406.18495
5. Ghosh et al. Aegis 2.0: A Diverse AI Safety Dataset and Risks Taxonomy. 2025. arXiv:2501.09004
6. Padhi et al. Granite Guardian. 2024. arXiv:2412.07724
7. Qwen Team. Qwen3Guard Technical Report. 2025. arXiv:2510.14276
8. Markov et al. A Holistic Approach to Undesired Content Detection in the Real World. AAAI 2023. arXiv:2208.03274
9. Sharma et al. Constitutional Classifiers: Defending against Universal Jailbreaks. 2025. arXiv:2501.18837
10. Anthropic. Constitutional Classifiers++: Efficient Production-Grade Defenses against Universal Jailbreaks. 2026. arXiv:2601.04603
11. Alain & Bengio. Understanding Intermediate Layers Using Linear Classifier Probes. 2016. arXiv:1610.01644
12. Zou et al. Representation Engineering: A Top-Down Approach to AI Transparency. 2023. arXiv:2310.01405
13. Zhao, Huang, Wu, Bau, Shi. LLMs Encode Harmfulness and Refusal Separately. 2025. arXiv:2507.11878
14. Zou et al. Improving Alignment and Robustness with Circuit Breakers. NeurIPS 2024. arXiv:2406.04313
15. Chen et al. Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons. 2024. arXiv:2406.14144
16. Wu et al. Legilimens: Practical and Unified Content Moderation for Large Language Model Services. ACM CCS 2024. arXiv:2408.15488
17. Han et al. SafeSwitch: Steering Unsafe LLM Behavior via Internal Activation Signals. 2025. arXiv:2502.01042
18. McKenzie et al. Detecting High-Stakes Interactions with Activation Probes. NeurIPS 2025. arXiv:2506.10805
19. Ashok & May. Language Models Can Predict Their Own Behavior. 2025. arXiv:2502.13329
20. Meyoyan & Del Corro. A BERTology View of LLM Orchestrations: Token- and Layer-Selective Probes for Efficient Single-Pass Classification. ACL 2026. arXiv:2601.13288
21. LLM Safety From Within: Detecting Harmful Content with Internal Representations (SIREN). ACL 2026. arXiv:2604.18519
22. Khatri et al. Safety Beyond the Interface: Detecting Harm via Latent States in Large Language Models. 2026. arXiv:2609.19472
23. Speculative Probing: LLM Monitoring at Speculative-Decoding Cost. 2026. arXiv:2608.28099
24. Goldowsky-Dill et al. Detecting Strategic Deception Using Linear Probes. 2025. arXiv:2502.03407
25. Bailey et al. Obfuscated Activations Bypass LLM Latent-Space Defenses. ICLR 2026. arXiv:2412.09565
26. Beyond Red-Teaming: Formal Guarantees of LLM Guardrail Classifiers. 2026. arXiv:2605.10901
27. Vovk, Gammerman, Shafer. Algorithmic Learning in a Random World. Springer, 2005.
28. Angelopoulos & Bates. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. 2021. arXiv:2107.07511
29. Bates, Angelopoulos, Lei, Malik, Jordan. Distribution-Free, Risk-Controlling Prediction Sets. JACM 2021. arXiv:2101.02703
30. Angelopoulos, Bates, Candès, Jordan, Lei. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. 2021. arXiv:2110.01052
31. Angelopoulos, Bates, Fisch, Lei, Schuster. Conformal Risk Control. ICLR 2024. arXiv:2208.02814
32. Gupta, Podkopaev, Ramdas. Distribution-free Binary Classification: Prediction Sets, Confidence Intervals and Calibration. NeurIPS 2020.
33. Geifman & El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS 2017.
34. Tibshirani, Barber, Candès, Ramdas. Conformal Prediction Under Covariate Shift. NeurIPS 2019.
35. Yadkori et al. Mitigating LLM Hallucinations via Conformal Abstention. 2024. arXiv:2405.01563
36. Jung, Brahman, Choi. Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement. ICLR 2025. arXiv:2407.18370
37. Ji et al. BeaverTails: Towards Improved Safety Alignment of LLM via a Human-Preference Dataset. NeurIPS 2023. arXiv:2307.04657
38. Ji et al. PKU-SafeRLHF: Towards Multi-Level Safety Alignment for LLMs with Human Preference. 2024.
39. Mazeika et al. HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal. 2024. arXiv:2402.04249
40. Chao et al. JailbreakBench: An Open Robustness Benchmark for Jailbreaking LLMs. 2024. arXiv:2404.01318
41. Jiang et al. WildTeaming at Scale: From In-the-Wild Jailbreaks to (Adversarially) Safer Language Models. 2024. arXiv:2406.18510
42. Röttger et al. XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs. 2023. arXiv:2308.01263
43. Lin et al. ToxicChat: Unveiling Hidden Challenges of Toxicity Detection in Real-World User-AI Conversation. 2023. arXiv:2310.17389
