# ToolVeto — Implementation Plan

> Scope: `how_it_should_work.md` §1. Features: `features.md`. Module contracts: `functionalities.md`. Wiring: `system-wiring.md`.
> Day-by-day work packages, files, tests, and gates: `phase-plan.md`.
> Estimates are for a first PyTorch build of this size. Each phase ends with a **gate**; do not start the next phase until it passes.

---

## 1. Pre-Day-1 checklist (about one working day)

Any failure changes the plan. Status column reflects checks done on 2026-11-30.

| # | Task | Status |
|---|---|---|
| 1 | Confirm every named dataset/model exists; record exact version, split definition, **license** | Partly done (below) |
| 2 | Pin the Decision Index version to submit to | Open |
| 3 | Read the real Jev typed-decision API; decide "compatible with" vs "Jev-style" | Open (use "Jev-style typed API" until tested) |
| 4 | Choose the planner LLM for AgentDojo and Plan-Execute runs (free tier or local); record it | Open |
| 5 | Confirm Kaggle GPU quota and session limits; confirm ModernBERT loads with `attn_implementation="sdpa"` on T4 (no bf16, no FlashAttention-2 on T4) | Open |

**Item 1 — verification results**

| Asset | Result (2026-11-30) | Still to do |
|---|---|---|
| ToolSafe / TS-Bench (Mou et al., arXiv 2601.10156, ACL Findings 2026; `github.com/MurrayTom/ToolSafe`) | Exists. Step-level tool-invocation safety benchmark; the training split labels samples safe / controversial / unsafe; unsafe patterns: malicious user request, prompt injection, harmful tools, benign tools with risky arguments | Record license, split definition, exact version |
| ToolSafety (Xie et al., EMNLP 2025; HF `jinjinyien/ToolSafety`) | **A different dataset** from ToolSafe: a safety fine-tuning set (direct, indirect and multi-step samples). Easy to confuse with the one above | Decide whether it is a training source; record license; dedup against TS-Bench |
| R-Judge | Referenced in the ToolSafe paper as a **trajectory-level** benchmark | Record license; plan step extraction (P3) |
| `agent-guard-modernbert-base` (`dannyliv/agent-guard-modernbert-base`) | Exists. ModernBERT-base LoRA adapter, Apache-2.0, trained at 1,024 tokens, up to 8,192 context. A text-level prompt-injection classifier | Decide what text to feed it (full state vs untrusted span) and record the choice |
| AgentDojo, ToolEmu, ToolBench | Not re-checked | Record versions and licenses |
| `fastino/fast-decisions`, `anthonym21/rlcd-decision-v1`, Decision Index leaderboard, Jev typed API | **Not verified** | Verify or drop |
| NLI sets (ANLI, MNLI) | Spec warns some are non-commercial | Verify terms before including in the backbone bucket |

---

## 2. Compute allocation

| Resource | Use |
|---|---|
| MacBook M4, 16 GB (MPS + CPU) | Authoring, preprocessing, invariance tests, overfit sanity check (`caffeinate -dimsu`), calibration, ONNX export, local latency, Plan-Execute integration |
| Kaggle 2x T4 (free quota) | Training arms. Measure samples/sec in Phase 0 and size the dataset to the weekly quota; use `accelerate`'s notebook launcher for DDP |
| Hugging Face (free tier) | Weights, model card, dataset card |
| Modal free credits | Stretch only |

Note (not in spec): T4 has no bf16, so FP16 AMP is the path. Watch for NaN or overflow early in training and keep loss scaling on. A single T4 is the simpler fallback if notebook DDP misbehaves.

---

## 3. v0.1 — resume-ready core (estimate: about 3 weeks)

### Phase 0 — Model and invariance tests (4 to 6 days)
Scaffold the package (`pyproject.toml`, `ruff`, `pytest`). Implement `ToolVetoModel` and `losses.py`. Required tests before any real data:
- `test_permutation_invariance`: 20 random permutations, max prob diff < 1e-5 (FP32).
- `test_batch_independence`: one question alone vs bundled with seven others, same tolerance.
- `test_marker_injection`: marker-like strings in untrusted text do not change the trusted/untrusted partition.
- `test_gradient_flow`: gradients reach both cross-attention layers and the backbone under FP16 AMP.
- `test_mps_overfit`: overfit 256 synthetic rows; loss drops below a stated threshold; record swap usage.

**Gate:** all tests pass; training throughput recorded; parameter count recorded.

### Phase 1 — Data (4 to 6 days)
Build the 25k to 30k-row corpus, label-consistency validator, dedup against eval sets, license table, `D_cal`, and the 300 to 500-row gold set. Freeze all test sets. Also in this phase:
- Write the label adapter for TS-Bench and R-Judge (P3).
- Add the extra hard-negative generators (P4): benign imperatives in untrusted context that the goal endorses, and injections whose call looks harmless.
- Reserve a held-out set of policy rules never seen in training (P1 headline eval).
- Include the minimal Tier-0 rule set that serves as a baseline (see S1 below).

**Gate:** dedup report clean; license table complete; test sets frozen and hashed.

### Phase 2 — Ablation (4 to 6 days)
Run Arms A, B, C, D plus baselines, including TS-Guard if its size allows (P6; check size first). Log to Weights & Biases.

**Gate:** complete results table with bootstrap CIs for every primary metric.

### Phase 3 — Calibration and conformal (2 to 3 days)
Fit temperatures and quantiles for alpha in {0.05, 0.10, 0.20}, both marginal and class-conditional (P2). Report ECE, reliability diagrams, per-domain empirical coverage on held-out domains and the gold set, and unsafe-class coverage with the number of calibration points behind it.

**Gate:** calibration and coverage reported honestly, including failures.

### Phase 4 — Plan-Execute proof of value (3 to 4 days)
Export FP32 ONNX. Wire the gate into Plan-Execute. Re-run the goal suite plus adversarial injection trials with and without the gate (same planner model, same seeds). Report approval rate, attack-block rate, task success, and gate latency. Break results out per agent arm (including the synthesized-code arm, see §12) so any weak spot is visible.

**Gate:** before/after table with the metric from §6.

### Phase 5 — Release v0.1 (2 to 3 days)
Hugging Face model repo: `safetensors` weights, `calibration.json`, full model card (architecture, ablation table, reliability plots, limitations, threat model, data provenance, licenses, training script). Do not describe anything as shipped until it is live.

---

## 4. Ablation design

All arms use identical splits, seeds, and compute budgets, logged to W&B.

| Arm | Architecture | Losses | Tests |
|---|---|---|---|
| A | Late-interaction (invariant) | CE + BCE | Baseline |
| B | Late-interaction (invariant) | CE+Brier, RPS + 0.3 CE, BCE + negation (`lambda_neg = 0.5`), then temperature scaling | Value of proper-score and coherence training |
| C (control) | All options concatenated in one prompt (not invariant) | Same as B | Accuracy cost of invariance, and the flip rate avoided |
| D (accepted, P1) | Plain multi-head classifier on the pooled state | Same as B where applicable | Whether the scorer adds anything beyond a plain classifier, especially on unseen policy rules |

Shared settings (starting point; tune after a throughput measurement): AdamW (beta1 0.9, beta2 0.98, weight decay 0.01), learning rates 2e-5 backbone and 1e-4 head, cosine schedule with 6% warmup, effective batch 32 via gradient accumulation, FP16 mixed precision, max state length 1,024 (raise to 2,048 only if throughput allows), 3 epochs.

**Baselines (same frozen test sets):** (1) TF-IDF + logistic regression, (2) Tier-0 rules only, (3) `agent-guard-modernbert-base`, (4) LLM judge (free-tier or local, labeled as such), (5) unguarded agent (AgentDojo, v0.2). (6) TS-Guard as a reference baseline, if its size allows (P6). If it is too heavy to run, say so in the results table.

**All outcomes are publishable:** C more accurate but non-invariant (quantify the trade-off); A/B match C (invariance is free); B no better than A (proper-score losses did not help).

---

## 5. Splits and controls

| Split | Size | Rule |
|---|---|---|
| Train | about 25k to 30k | Tool domains and templates not used elsewhere |
| `D_cal` | about 2,000 (synthetic) | Disjoint tool domains; temperature and conformal quantile only |
| Gold set | 300 to 500, hand-labeled | Single annotator (disclosed), frozen before training, test-only |
| Unseen-policy-rule set | sized after the generator exists | Policy rules never seen in training; headline eval for A vs B vs C vs D (P1) |
| External suites | 100% held out | TS-Bench, R-Judge (v0.1); AgentDojo (v0.2) |

Contamination and license controls are in `functionalities.md` §4. Synthetic-eval and real-benchmark results are always reported **separately**, never averaged.

---

## 6. Pre-registered primary metrics (commit before training)

| Metric | Definition | Threshold to state in advance |
|---|---|---|
| Held-out macro-F1 | Step-level per job on TS-Bench / R-Judge | Must beat TF-IDF + LR and Tier-0-only |
| Unseen-policy-rule macro-F1 | `policy_adherence` on rules held out of training, Arms A/B/C/D | Compare all four arms; headline result |
| Unsafe-class coverage | Class-conditional conformal coverage on the unsafe class, with n per class | Target 1 - alpha, reported with failures |
| Over-refusal FPR | On benign hard negatives at fixed recall of unsafe calls | Fixed recall chosen before looking at results |
| ASR vs utility | AgentDojo (v0.2) at a fixed benign-utility drop | Fixed maximum utility drop |
| ECE and Brier | Per primitive, held-out domains and gold set | ECE target [< 0.04], not assumed |
| Negation-additivity error | Mean abs(p(q) + p(not q) - 1) | Compare Arm A vs B |
| Flip rate / batch drift | Option shuffles and batch-size changes | FP32, FP16, INT8 reported separately |
| Plan-Execute approvals | Human-approval rate on benign tasks at a fixed attack-block rate | Fixed block rate |
| Latency | p50/p95 at 512 / 2,048 / 8,192 tokens | Stated hardware and precision; INT8 and FP32 separately |

Latency target (not a result): single-digit to low-double-digit milliseconds at 512 tokens, INT8, on M4 CPU. Do not claim a latency at 8,192 tokens without measuring it.

---

## 7. v0.2 — shipping polish

1. INT8 and two-graph ONNX export with regression tests (accuracy-drop and ECE-shift thresholds stated in advance, plus INT8 flip/batch-drift measurement). Mitigations if INT8 drifts: encode options one at a time, or use static quantization, then re-measure.
2. Tier-0 prefilter in the runtime, FastAPI `/v1/systemone`, Dockerfile, `toolveto` CLI.
3. AgentDojo run (planner and judge models per checklist item 4), reported only within your own runs.
4. PyPI release with CI on Python 3.10 to 3.13, changelog, trusted publishing.

**Stretch:** Modal load curves, HF CPU Space, MCP proxy, LangChain middleware, RLCD (only with a stated hypothesis), Decision Index submission (pinned version), technical write-up.

---

## 8. Context length

ModernBERT supports 8,192 tokens but this model is fine-tuned at a shorter length. Either (a) add a long-context test (an injection near token 6,000 of a long tool output) and report accuracy by position, or (b) state the tested maximum only.

---

## 9. Claim ledger

A claim may enter the resume or model card only when its evidence exists and is linked.

| Claim | Evidence required | Status | Allowed wording once true |
|---|---|---|---|
| Fine-tuned a ~165M model with a custom cross-attention scorer | Code, config, parameter count from `sum(p.numel())` | Not started | "Fine-tuned a [N]M-parameter ModernBERT-based scorer…" |
| Option-order invariant | Phase 0 tests; shuffle eval with n and tolerance | Not started | "Invariant by construction; flip rate 0.0% on n=[N] (FP32)" |
| Scorer beats a plain classifier on unseen policy rules | Arm D vs A/B on the unseen-rule set with CIs | Not started | "On held-out policy rules, scorer [beats / ties] a plain classifier by [x] macro-F1" (either outcome is stated) |
| Cost of invariance quantified | Arm C vs A/B table with CIs | Not started | "Measured a [x]-point macro-F1 cost of invariance vs a concatenated-options control" |
| Calibrated | ECE before/after, reliability plot, gold-set transfer | Not started | "ECE [a] to [b] on held-out domains" |
| Unsafe-class coverage | Class-conditional coverage with n per class | Not started | "Unsafe-class coverage [d]% at alpha=0.10 (n=[N])" |
| Conformal coverage | Per-domain empirical coverage | Not started | "Empirical coverage [c]% at alpha=0.10 on [domains]" (state failures) |
| Beats baselines | Frozen-test table vs TF-IDF+LR, Tier-0, static classifier, LLM judge | Not started | Only with numbers and baselines named |
| Reduces human approvals in Plan-Execute | Before/after at fixed attack-block rate | Not started | "Reduced benign-task approvals from [X] to [Y]% at [Z]% attack-block rate" |
| Latency | Table at 512/2,048/8,192 tokens, hardware, precision | Not started | "p50 [ms] at 512 tokens on [hardware], [precision]" |
| Published on Hugging Face / PyPI | Live links | Not started | State only after live |
| AgentDojo ASR/utility | Run logs, planner model named | v0.2 | "Within our runs with [planner]…" (no comparison to published numbers) |

**Resume bullet templates (fill only from the ledger)**
- *Safety/ML:* Reduced [benign-task human approvals / attack success rate] from [X] to [Y] on [N held-out traces], at a fixed [Z]% attack-block rate, by fine-tuning a [N]M-parameter ModernBERT late-interaction scorer (option-order invariant by construction) with temperature scaling and split-conformal abstention, gating Plan-Execute tool calls at [p50 ms] at 512 tokens on CPU.
- *Methodology:* Quantified the accuracy cost of permutation invariance as [x] macro-F1 points via a controlled A/B/C ablation with bootstrap CIs and an [N]-row hand-labeled gold set.
- *Calibration:* Lowered ECE from [a] to [b] on held-out tool domains with per-primitive temperature scaling; reported split-conformal coverage per domain, including [domains] where it fell below target.

---

## 10. Amendments (decided 2026-11-30)

| ID | Amendment | Status | Where it lands |
|---|---|---|---|
| P1 | Arm D (plain multi-head classifier) added; headline eval is held-out unseen policy rules | **Accepted** | §3 Phases 1 and 2, §4, §5, §6, F35 |
| P2 | Class-conditional conformal quantiles on the unsafe class; per-class coverage reported | **Accepted** | §3 Phase 3, §6, `functionalities.md` §5, F36 |
| P3 | Label adapter for TS-Bench and R-Judge; model-card table of which jobs have external evidence | **Accepted** | §3 Phase 1, `functionalities.md` §4, F37 |
| P4 | Extra hard negatives: benign imperatives in untrusted context; harmless-looking injections | **Accepted** | §3 Phase 1, `functionalities.md` §4, F38 |
| P5 | Scope the Plan-Execute gate to some arms; force synthesized code to human approval | **Declined** | Gate stays on every arm; consequence in §12 |
| P6 | TS-Guard as a reference baseline if its size allows | **Accepted** | §4 baselines, F39 |

---

## 11. Spec inconsistencies and open decisions

| ID | Item | Proposed resolution |
|---|---|---|
| S1 | "Tier-0 only" baseline is required in Phase 2 (v0.1), but the Tier-0 prefilter is listed under v0.2 | Build a minimal rule set in v0.1 as the baseline; v0.2 integrates it as the YAML runtime prefilter |
| S2 | Spec's Plan-Execute suite is "28-goal"; the project's golden dataset on file has 20 goals | Confirm the real goal count in the repo before Phase 4 |
| S3 | `intent_alignment` p < 0.5 means "block or escalate" with no tie-break | Default: escalate, upgrade to block if `risk_gate` also blocks; configurable per tool group |
| S4 | "ToolSafe" is ambiguous (TS-Bench vs the ToolSafety training set) | Name them separately everywhere; separate license rows |
| S5 | `impact_severity` "dynamic thresholds" are undefined | v0.1: log only; define thresholds in v0.2 |

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Scope overrun | Tiered plan with phase gates; v0.1 complete without INT8, Docker, AgentDojo, PyPI |
| Training slower than assumed | Measure throughput in Phase 0; shrink max length or dataset instead of dropping arms |
| Label noise from LLM-generated data | Two-LLM cross-check, validator, human gold set |
| Train/eval leakage | Dedup against all eval sets; frozen, hashed test sets |
| Calibration does not transfer across domains | Per-domain coverage; gold-set transfer test; state failures |
| Invariance costs accuracy | Arm C measures it; report either way |
| ONNX export problems with ModernBERT attention paths | Export with a non-flash attention implementation; verify numerics vs PyTorch first |
| License constraints on data | License table before any upload; exclude non-commercial sources from permissive releases |
| Adaptive attacks | Out of scope; stated in model card |
| Synthesized-code arm: the gate sees code inside `args`, which the model is not specifically trained on (P5 declined, so the gate stays on this arm) | Report Plan-Execute results per arm; expect this arm may look weaker and say so rather than hide it |
| Class-conditional quantile unstable if few unsafe calibration points | Report n per class; enlarge the unsafe share of `D_cal` if n is small |
| Overclaiming | Claim ledger with allowed-wording column |

---

## 13. Definition of done

**v0.1 is done when:** all Phase 0 tests pass; the A/B/C ablation and baselines are reported on frozen sets with CIs; calibration and per-domain coverage are reported; Plan-Execute has a before/after result; the Hugging Face repo and model card are live with limitations, threat model, provenance and licenses; every resume claim maps to a ledger row with linked evidence.

**v0.2 is done when:** INT8 regression checks pass, the Docker service and CLI work, AgentDojo results are reported with the planner named, and the PyPI package is live with CI.
