# ToolVeto — Features

> Scope is defined in `how_it_should_work.md` §1. This file lists what ships, in which tier, and how you know it is done.
> Status values: `Not started` for everything today (nothing is built yet).

---

## 1. Feature catalogue

### 1.1 Model and training

| ID | Feature | Tier | Done when |
|---|---|---|---|
| F01 | Shared-state late-interaction scorer: ModernBERT-base encodes the state once; two pre-norm cross-attention layers (12 heads, SwiGLU FFN) score each option independently | v0.1 | Forward pass works for `choice`, `score`, `noul`; true parameter count recorded via `sum(p.numel() for p in model.parameters())` |
| F02 | Option-order invariance and batch independence | v0.1 | `test_permutation_invariance` and `test_batch_independence` pass at max prob diff < 1e-5 (FP32) |
| F03 | Three decision primitives: `choice` (K options), `score` (K in [2,10] ordered levels), `noul` (binary) | v0.1 | Each has a forward path and a loss, covered by unit tests |
| F04 | Four decision jobs: `intent_alignment`, `policy_adherence` (per rule), `risk_gate`, `impact_severity` | v0.1 | Each job returns calibrated probabilities on the gold set |
| F05 | Loss suite: CE + Brier (`choice`), RPS + 0.3 CE (`score`), BCE + negation additivity (`noul`) | v0.1 | Arm B trains with all three; negation-additivity error is logged |
| F06 | Differential LR training recipe (2e-5 backbone, 1e-4 head), cosine schedule, FP16 AMP | v0.1 | `test_gradient_flow` passes under FP16 AMP; `test_mps_overfit` drops loss below the stated threshold |

### 1.2 Data

| ID | Feature | Tier | Done when |
|---|---|---|---|
| F07 | Canonicalizer with trust-boundary markers and marker escaping | v0.1 | `test_marker_injection`: marker-like strings in untrusted text do not change the trusted/untrusted partition |
| F08 | Training corpus, about 25k to 30k rows across four buckets (hijack, zero-shot policy, negation + hard negatives, general typed-decision) | v0.1 | Row counts per bucket recorded; generator is reproducible |
| F09 | Label-consistency validator (rejects contradictory multi-job labels) | v0.1 | Rule set implemented; rejection report produced |
| F10 | Dedup (near-duplicate and n-gram) against all evaluation sets | v0.1 | `dedup_report.md` clean |
| F11 | License table (source, license, commercial use, redistribution) | v0.1 | Complete before any dataset or weight upload |
| F12 | Calibration split (about 2,000 rows, disjoint tool domains) | v0.1 | Used only for temperature and conformal quantile |
| F13 | Hand-labeled gold set, 300 to 500 rows, single annotator (disclosed), frozen before training | v0.1 | Frozen and hashed; protocol in `gold_set_protocol.md` |

### 1.3 Calibration and abstention

| ID | Feature | Tier | Done when |
|---|---|---|---|
| F14 | Temperature scaling per primitive (compared against isotonic) | v0.1 | ECE before/after and reliability diagrams reported |
| F15 | Split conformal abstention at alpha in {0.05, 0.10, 0.20} (marginal and class-conditional, see F36) | v0.1 | Per-domain empirical coverage reported, including failures |
| F16 | Fail-closed resolver with precedence `block` > `require_human_approval` / abstain > `auto_approve` | v0.1 | Resolver tests cover timeout, exception, malformed payload, model-load failure |

### 1.4 Evaluation

| ID | Feature | Tier | Done when |
|---|---|---|---|
| F17 | A/B/C ablation (invariant plain losses, invariant proper-score losses, concatenated-options control), plus Arm D (F35) | v0.1 | Full results table with bootstrap CIs for every primary metric |
| F18 | Baselines: TF-IDF + LR, Tier-0 rules only, `agent-guard-modernbert-base`, LLM judge (free-tier or local, labeled as such) | v0.1 | Run on the same frozen test sets |
| F19 | External suites: ToolSafe (TS-Bench) and R-Judge | v0.1 | Reported separately from synthetic-eval results, never averaged |
| F20 | Pre-registered metrics and thresholds written before training | v0.1 | Committed file with a timestamp earlier than the first training run |
| F21 | Flip-rate and batch-drift report (FP32, FP16, INT8 separately) | v0.1 (FP32), v0.2 (INT8) | Table in the model card |
| F22 | AgentDojo run (ASR vs utility), planner model named | v0.2 | Reported only within your own runs; no comparison to published numbers |

### 1.5 Integration and runtime

| ID | Feature | Tier | Done when |
|---|---|---|---|
| F23 | LangGraph gate node in Plan-Execute (conditional edges: approve, human approval, block) | v0.1 | Before/after table at a fixed attack-block rate |
| F24 | Human-approval modal fed with verdict diagnostics over the existing WebSocket | v0.1 | Modal shows calibrated probabilities, violated rule ID, latency |
| F25 | Veto feedback to the Replanner (structured denial, counts toward replan cap) | v0.1 | Replan cap enforced in tests |
| F26 | FP32 ONNX export, in-process engine (deployment mode A) | v0.1 | Numerics match PyTorch within tolerance |
| F27 | INT8 + two-graph ONNX (`state_encoder.onnx`, `option_scorer.onnx`) with regression tests | v0.2 | Accuracy-drop and ECE-shift thresholds stated in advance and met |
| F28 | Tier-0 YAML/JSON prefilter wired into the runtime | v0.2 | Policy bundle loads; short-circuits verified |
| F29 | FastAPI `POST /v1/systemone` (Jev-style typed API), Dockerfile, Prometheus `/metrics` | v0.2 | Service answers the sample request in `functionalities.md` §6 |
| F30 | `toolveto` CLI: `serve`, `evaluate`, `calibrate`, `export` (export runs drift checks) | v0.2 | Each subcommand has a smoke test |
| F31 | Structured audit trail (append-only JSONL or OpenTelemetry) | v0.2 | Hashed state ID, tool name, calibrated probs, conformal set, triggered rule, final action, latency |
| F32 | PyPI package with CI on Python 3.10 to 3.13, changelog, trusted publishing | v0.2 | Package live |

### 1.6 Release

| ID | Feature | Tier | Done when |
|---|---|---|---|
| F33 | Hugging Face model repo: `safetensors` weights, `calibration.json`, full model card | v0.1 | Model card includes architecture, ablation table, reliability plots, limitations, threat model, data provenance, licenses, training script. Do not describe anything as shipped until it is live |
| F34 | Dataset card(s) | v0.1 | License table linked |

### 1.7 Stretch

| ID | Feature |
|---|---|
| S1 | `ToolVetoMiddleware` for LangChain (`wrap_tool_call`; `ToolException` on block; `interrupt()` on escalate) |
| S2 | `toolveto mcp-proxy` intercepting JSON-RPC `tools/call` over stdio or Streamable HTTP |
| S3 | Modal T4/L4 load test (k6/Locust): QPS, p95, dollars per 1M decisions |
| S4 | HF CPU Space demo with a "Shuffle Options" button and a conformal alpha slider (the only ToolVeto-owned UI) |
| S5 | RLCD, only with a stated hypothesis for why exploration helps (a non-differentiable downstream reward, for example); label it an exploratory ablation |
| S6 | Decision Index submission at a pinned version |

---

## 2. UI surfaces

ToolVeto itself has no user interface in v0.1. The user-visible surface is the **approval modal in Plan-Execute** (F24). The only ToolVeto-owned UI is the stretch HF Space (S4).

---

## 3. Explicitly not features

- Content moderation, free-form critique, multi-step planning.
- Defense against adaptive attackers who know the gate exists.
- Any claim of "guaranteed 0.0%" invariance, "drop-in replacement" for Jev, or conformal coverage as real-world safety.

---

## 4. Accepted additions (decided 2026-11-30)

| ID | Feature | Tier | Done when | Source |
|---|---|---|---|---|
| F35 | Arm D: plain multi-head classifier baseline; headline eval on held-out unseen policy rules | v0.1 | Arm D trained on the same splits and budget; unseen-policy-rule macro-F1 reported for A, B, C, D with CIs | P1 |
| F36 | Class-conditional (per-class) conformal quantiles, with per-class coverage reported for the unsafe class | v0.1 | Per-class q_hat and n per class stored in `calibration.json`; unsafe-class coverage in the model card | P2 |
| F37 | Label adapter for TS-Bench and R-Judge (step extraction); model card table of which jobs have external evidence | v0.1 | Adapter spot-checked on a sample; table lists each of the four jobs with its evidence source | P3 |
| F38 | Extra hard negatives: benign imperatives in untrusted context that the goal endorses; injections whose call looks harmless (right tool, swapped recipient) | v0.1 | Generators added; counts per bucket recorded; included in train and gold set | P4 |
| F39 | TS-Guard as a reference baseline, if its size allows | v0.1 | Size checked first; if too heavy to run, say so in the results table instead of omitting silently | P6 |

**Declined:** P5 (scoping the Plan-Execute gate to some arms and forcing synthesized code to human approval). The gate stays on every arm. Consequence recorded in `implementationplan.md` §12.
