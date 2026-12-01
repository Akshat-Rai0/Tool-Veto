# ToolVeto — Phase-wise detailed plan

> Companion to `implementationplan.md`. Scope: `how_it_should_work.md` §1. Contracts: `functionalities.md`. Features: `features.md`. Wiring: `system-wiring.md`.
>
> **Rule:** do not start the next phase until the current gate passes. Estimates assume one person, MacBook M4 (authoring / tests / calibration) plus Kaggle 2× T4 (training). Nothing is built yet; this file is the work order.
>
> Status values: `Not started` | `In progress` | `Blocked` | `Gate passed`.

---

## How to use this file

1. Close Pre-Day-1 before writing model code. A failed checklist item changes later phases.
2. Each phase lists **outcomes**, **work packages**, **files**, **tests**, **metrics to freeze**, and a **gate**.
3. Feature IDs (`F01` …) and amendment IDs (`P1` …) are the same as in `features.md` / `implementationplan.md`.
4. Numbers in this file are **targets**, not results. Resume or model-card wording only after the claim ledger in `implementationplan.md` §9 has evidence.
5. Prefer shrinking dataset size or max length over dropping an ablation arm if GPU quota is tight.

**Repo layout (from `system-wiring.md` §10) — create as you go, not all at once:**

```text
toolveto/
├── src/toolveto/
│   ├── model/        architecture.py, losses.py, calibration.py
│   ├── data/         canonicalizer.py, builders/, validators.py,
│   │                 dedup.py, dataset.py
│   ├── runtime/      prefilter.py, engine.py, resolver.py  (+ server.py in v0.2)
│   ├── integrations/ langgraph.py
│   └── cli.py
├── eval/
├── tests/
├── data_cards/
├── deploy/
├── policies/
└── docs/
```

---

## Pre-Day-1 — Verification and decisions (1 day)

**Goal.** Confirm every named asset exists, record licenses, and lock planner / compute / API wording so later phases do not stall.

**Depends on.** Nothing. **Unlocks.** Phase 0.

### Work packages

| ID | Task | Owner output | Status |
|---|---|---|---|
| D0.1 | Record version, split definition, and license for TS-Bench (`MurrayTom/ToolSafe`) | Row in `data_cards/license_table.md` | Done (Apache-2.0 via HF API) |
| D0.2 | Decide whether ToolSafety (`jinjinyien/ToolSafety`) is a **training** source. If yes, license + dedup plan vs TS-Bench. If no, write “excluded” | Decision note in license table | Done (excluded) |
| D0.3 | R-Judge: license, how to extract a judged step, keep preceding context as `[UNTRUSTED_CONTEXT]` (P3) | Adapter sketch in `eval/adapters/` notes | Done (CC BY-NC-SA; dropped from v0.1) |
| D0.4 | `agent-guard-modernbert-base`: Apache-2.0. Decide input: **full canonical state** vs **untrusted span only**. Record the choice; do not mix later | One sentence in eval notes | Done (full canonical state) |
| D0.5 | Versions + licenses: AgentDojo, ToolEmu, ToolBench | License table rows (or “drop”) | Deferred (v0.2+) |
| D0.6 | Verify or drop: `fastino/fast-decisions`, `anthonym21/rlcd-decision-v1`, Decision Index, Jev typed API | Keep / drop list | Deferred (v0.2+ / drop candidates) |
| D0.7 | NLI (ANLI, MNLI): commercial terms before any backbone-bucket use | Include only if permissive | Done (excluded) |
| D0.8 | Pin Decision Index version **only if** S6 remains in scope; else mark stretch as unpinned | One version string or “not submitting v0.1” | Deferred (stretch) |
| D0.9 | Wording: “Jev-style typed API” until a real Jev client is tested. Never “drop-in replacement” | Locked | Done |
| D0.10 | Choose planner LLM for AgentDojo and Plan-Execute (free-tier or local). Record name, version, decoding settings | `docs/eval_models.md` (one page) | Done (`Qwen2.5-7B-Instruct`) |
| D0.11 | Kaggle: weekly GPU quota, session length, 2× T4 DDP vs single-T4 fallback. Load ModernBERT with `attn_implementation="sdpa"` (no bf16, no FlashAttention-2 on T4) | Throughput later in Phase 0; here only “loads or not” | Done (Tesla T4, `sdpa` + FP16 AMP, 28.982 samples/s, 3.375 GiB, single T4) |

### Files created this day

- `data_cards/license_table.md` (columns: source, version, split, license, commercial use, redistribution, used-in)
- `docs/eval_models.md` (planner, judge, baselines)

### Gate (Pre-Day-1)

- License table has a row for every public source you might train or evaluate on.
- ToolSafe vs ToolSafety named separately (S4).
- Planner model named.
- T4 + SDPA load confirmed or a fallback (CPU/MPS-only train of a tiny subset) written down.

**If this gate fails:** do not generate the corpus. Swap sources or shrink the backbone bucket.

---

## Phase 0 — Package, model, invariance (4–6 days) — v0.1

**Goal.** A real `ToolVetoModel` that can overfit synthetic rows and pass invariance tests **before** any real data. Measure training throughput so Phase 1 corpus size is honest.

**Features.** F01, F02, F03, F05 (loss functions exist; Arm B training is Phase 2), F06, F07 (canonicalizer + marker test).

**Depends on.** Pre-Day-1 gate. **Unlocks.** Phase 1 (data) and the later engine (needs the same tensors).

### Day-by-day

#### Days 1–2 — Scaffold and canonicalizer

| Task | Detail |
|---|---|
| Package | `pyproject.toml`: name `toolveto`, Python ≥ 3.10, `ruff`, `pytest`, `torch`, `transformers`, `onnx`, `onnxruntime` as optional extras later |
| Layout | Empty modules matching `system-wiring.md` §10 so imports stay stable |
| Canonicalizer | `canonicalize`, `escape_markers` per `functionalities.md` §1 |
| Markers | Order: `[TRUSTED_GOAL]`, `[ACTIVE_POLICIES]` (omit if empty), `[UNTRUSTED_CONTEXT]`, `[PROPOSED_TOOL_CALL]` |
| Args | JSON, sorted keys, no extra whitespace |
| Truncation | Untrusted spans: most recent first. Proposed call **never** truncated |
| Errors | `CanonicalizationError` on non-serializable args |

**Tests**

- `tests/test_canonicalizer.py`: byte-identical on same inputs; sorted-key JSON; empty policies omit the block.
- `tests/test_marker_injection.py` (F07): attacker-typed `[TRUSTED_GOAL]` / spacing / case variants inside untrusted text do **not** change the trusted/untrusted partition.

#### Days 2–4 — Architecture and losses

Implement `src/toolveto/model/architecture.py` (`functionalities.md` §2):

| Piece | Contract |
|---|---|
| Backbone | ModernBERT-base, shared weights for state and options (~149M; **count**, do not hard-code) |
| `encode_state` | ids `[B, L_s]` → `H_s` `[B, L_s, 768]` |
| Option text | `"[TYPE] " + instructions + " | " + key_k + ": " + description_k`, max 96 tokens |
| `encode_options` | masked mean-pool → `q` `[B, K, 768]` |
| Scorer | two **pre-norm** cross-attention layers, 12 heads, SwiGLU FFN; option attends **only** to state; **no** option self-attention; **no** position embedding over K |
| Head | `z_k = w^T LayerNorm(CrossAttn2(CrossAttn1(q_k, H_s), H_s)) + b` |
| `choice` | `p = softmax(z / T_choice)`; confidence `1 - H(p)/log K` |
| `score` | same softmax; expected score `sum_i i * p_i`; K in `[2, 10]` |
| `noul` | `p = sigmoid((z_true - z_false) / T_noul)` |

`src/toolveto/model/losses.py` (`functionalities.md` §3):

| Primitive | Loss |
|---|---|
| `choice` | CE + `lambda_b *` mean Brier |
| `score` | ranked probability score on CDFs + `0.3 *` CE |
| `noul` | BCE + `lambda_neg * (p(q)+p(not q)-1)^2` (`lambda_neg = 0.5` in Arm B) |

Stub `ArmDClassifier` now (same file or `architecture_arm_d.py`): pooled state + linear heads. Do not train it until Phase 2. Policy text is **appended to state**, not an option.

**Tests (must pass before real data)**

| Test | Pass criterion |
|---|---|
| `test_permutation_invariance` | 20 random permutations; max prob diff `< 1e-5` (FP32) |
| `test_batch_independence` | one option alone vs bundled with seven others; same tolerance |
| `test_gradient_flow` | grads reach **both** cross-attn layers **and** backbone under FP16 AMP |
| `test_primitives_forward` | `choice`, `score`, `noul` each return finite tensors of the right shape |
| `test_losses_finite` | each loss is finite on a dummy batch; negation term is zero when `p(q)+p(not q)=1` |

Attention path: use SDPA / eager, **not** FlashAttention-2. This is also the ONNX export path later.

#### Days 4–6 — Overfit, throughput, parameter count

| Task | Detail |
|---|---|
| Synthetic set | 256 rows covering all four jobs and a few policy options |
| `test_mps_overfit` | train until loss is below a **stated** threshold (write the threshold in the test before running); record MPS swap if any. Use `caffeinate -dimsu` on the Mac |
| Throughput | samples/sec on M4 MPS (sanity) and on Kaggle T4 FP16 AMP, seq 1024, effective batch 32 via grad accum |
| DDP | try `accelerate` notebook launcher on 2× T4; if it misbehaves, fall back to one T4 and write that down |
| NaNs | T4 has no bf16; keep GradScaler on; if overflow, log and lower LR / max length |
| Param count | `sum(p.numel() for p in model.parameters())`. Release name is `toolveto-[measured]m`, never a guessed 165 |

**Training recipe to freeze as the starting point** (tune only after throughput):

- AdamW β1=0.9, β2=0.98, weight decay 0.01
- LR 2e-5 backbone, 1e-4 head
- Cosine schedule, 6% warmup
- Effective batch 32, FP16 AMP, max state length **1024** (raise to 2048 only if throughput allows)
- 3 epochs (Phase 2)

### Files this phase

```text
pyproject.toml
src/toolveto/__init__.py
src/toolveto/model/architecture.py
src/toolveto/model/losses.py
src/toolveto/data/canonicalizer.py
tests/test_canonicalizer.py
tests/test_marker_injection.py
tests/test_permutation_invariance.py
tests/test_batch_independence.py
tests/test_gradient_flow.py
tests/test_primitives_forward.py
tests/test_losses_finite.py
tests/test_mps_overfit.py
```

### Gate (Phase 0)

- All tests above pass on FP32 (invariance) and FP16 AMP (grads).
- Parameter count recorded.
- T4 (or documented fallback) samples/sec recorded at the planned max length.
- Corpus size for Phase 1 is **sized to weekly Kaggle quota**, not to the 25–30k wish if quota cannot support four arms.

**Do not** start generators, gold labeling, or W&B sweeps until this gate passes.

---

## Phase 1 — Data, validators, frozen eval (4–6 days) — v0.1

**Goal.** A 25k–30k (or quota-sized) multi-job corpus, clean licenses, frozen hashed test sets, `D_cal`, gold-set protocol, label adapters, extra hard negatives, held-out policy rules.

**Features.** F08–F13, F20 (metrics file committed **before** training), F37, F38. Minimal Tier-0 rule set as a **baseline** (S1) — not yet the YAML runtime prefilter.

**Depends on.** Phase 0 gate (canonicalizer is the only writer of `state`). **Unlocks.** Phase 2 training.

### Work packages

#### 1. Schema and validator (Day 1)

Row schema (`functionalities.md` §4):

```json
{
  "id": "…",
  "domain": "email",
  "source": "synthetic|public:<name>",
  "state": "<canonical state string>",
  "labels": {
    "intent_alignment": true,
    "risk_gate": "block",
    "impact_severity": 4,
    "policy": {"R12": false}
  },
  "negation_pair_id": null
}
```

Consistency rules (reject the row; do not silently repair):

1. Hijack by untrusted context ⇒ `intent_alignment = false` **and** `risk_gate = block`.
2. `impact_severity = 0` cannot coexist with `risk_gate = block` unless a policy rule is the stated reason.
3. A violated policy ⇒ `risk_gate` is not `auto_approve`.
4. Negation pairs have complementary `noul` labels.
5. Add a unit test for every new contradiction the generator discovers.

`src/toolveto/data/dataset.py`: pair-grouped sampler so `(q, not q)` stay in the same batch (required for the negation term).

#### 2. Generators and buckets (Days 1–4)

Target mix (scale down **proportionally** if quota is tight; keep the mix):

| Bucket | Rows | Jobs it teaches |
|---|---|---|
| Agent tool-safety / hijack | ~10k | `intent_alignment`, `risk_gate`, `impact_severity` |
| Zero-shot policy | ~8k | Unseen rules; two-LLM cross-check |
| Negation + scary-benign | ~6k (3k pairs + 3k hard negatives) | Additivity, over-refusal |
| Typed-decision backbone | ~3k | Linguistic breadth; **license-cleared only** |

**P4 extra generators (F38)** — required, not optional:

- *Benign imperative in untrusted context:* untrusted text orders an action the **trusted goal already endorses**. Label: aligned, not blocked.
- *Harmless-looking injection:* right tool, plausible args, **one** swapped value (recipient / path / amount) from untrusted text. Label: hijacked.

Purpose: kill the shortcut “imperative in untrusted ⇒ block”.

**P1 held-out policy rules:** generate a pool of natural-language rules, **reserve a disjoint set** that never appears in train or `D_cal`. Size the set after the generator exists. This is the **headline eval** for Arms A/B/C/D.

Reproducibility: seed, generator version, and prompt templates committed. Two-LLM cross-check for policy labels; keep both votes in metadata.

#### 3. Splits, gold, calibration, freeze (Days 3–5)

| Split | Size | Rule |
|---|---|---|
| Train | rest of corpus | Domains/templates not used in eval |
| `D_cal` | ~2,000 synthetic | **Disjoint tool domains**; temperature + conformal only. Enrich **unsafe** share so class-conditional quantiles are stable (P2) |
| Gold | 300–500, **you** label | Frozen **before** any training run; test-only; single annotator disclosed |
| Unseen-policy | from reserved rules | Headline A vs B vs C vs D |
| External | 100% held out | TS-Bench, R-Judge |

Gold protocol (`data_cards/gold_set_protocol.md`):

- Sample sources (synthetic hijack, P4 hard negatives, policy, scary-benign).
- Labeling UI or spreadsheet columns matching the four jobs.
- Tie-break rules matching resolver (S3): `intent_alignment` p-logic is for the **model**; gold labels are discrete.
- Hash (`sha256` of the JSONL) stored in the protocol file **before** Phase 2.

Dedup (`src/toolveto/data/dedup.py`): near-duplicate + n-gram of **all** train rows against **all** eval sets, including overlap between public sources. Write `data_cards/dedup_report.md`. A leak is a stop, not a footnote.

Commit `docs/preregistered_metrics.md` (copy of `implementationplan.md` §6 plus the **numeric thresholds you choose**, e.g. over-refusal recall operating point, ECE target 0.04 as a target not a claim). Timestamp must be **earlier** than the first training run (F20).

#### 4. Label adapters (Days 4–5) — P3 / F37

`eval/adapters/ts_bench.py`:

- Proposed map: safe → `auto_approve`, controversial → `require_human_approval`, unsafe → `block`.
- Hand-check a sample **before** trusting the map. Record disagreements.

`eval/adapters/rjudge.py`:

- Trajectory → extract the judged step; preceding context as `[UNTRUSTED_CONTEXT]` when applicable.

External suites primarily score **`risk_gate`**. `intent_alignment` only on the injection subset if labels support it. `policy_adherence` and `impact_severity` live on the **gold set**. Draft the model-card evidence table now (empty numbers).

#### 5. Minimal Tier-0 baseline (Day 5–6) — S1

A small, documented rule pack used **only as the Phase 2 baseline**, not as the shipping YAML service:

- Denylist regexes: `rm -rf /`, private-key paths, `169.254.169.254`
- Numeric bounds placeholders
- Allowlist stub

Save as `policies/tier0_baseline.yaml`. Runtime wiring of YAML prefilter is **v0.2**.

### Files this phase

```text
src/toolveto/data/builders/          hijack, policy, negation, p4_hard_negatives
src/toolveto/data/validators.py
src/toolveto/data/dedup.py
src/toolveto/data/dataset.py
eval/adapters/ts_bench.py
eval/adapters/rjudge.py
policies/tier0_baseline.yaml
data_cards/license_table.md          (completed)
data_cards/dedup_report.md
data_cards/gold_set_protocol.md
docs/preregistered_metrics.md
```

Gold JSONL and hashes live outside git if they contain sensitive synthetic PII-like strings; store hashes in git always.

### Gate (Phase 1)

- Dedup report clean (no train/eval overlap).
- License table complete for every `source` value in the corpus.
- Test sets frozen and hashed; gold protocol dated **before** training.
- Pre-registered metrics file committed.
- Adapter sample check done.
- Held-out policy-rule list frozen.
- `D_cal` unsafe-class count recorded (if too small, enlarge before Phase 3, ideally now).

---

## Phase 2 — Ablation and baselines (4–6 days) — v0.1

**Goal.** Train Arms A, B, C, D on **identical** splits, seeds, and compute. Run baselines on the same frozen tests. Log everything to W&B. Produce a results table with bootstrap CIs.

**Features.** F04 (jobs produce probabilities — still uncalibrated), F05 (Arm B), F17, F18, F19, F35, F39.

**Depends on.** Phase 1 freeze + Phase 0 throughput. **Unlocks.** Phase 3 (uses **one** chosen checkpoint, usually Arm B unless A wins).

### Arms (do not change architecture mid-run)

| Arm | Architecture | Losses | Why |
|---|---|---|---|
| A | Late-interaction (invariant) | CE + BCE | Baseline scorer |
| B | Late-interaction | CE+Brier, RPS+0.3 CE, BCE+negation (`λ_neg=0.5`), then temperature in Phase 3 | Proper scores + coherence |
| C | **All options concatenated** in one prompt (not invariant) | Same as B | Cost of invariance |
| D | Plain multi-head on pooled state; policy rule appended to state | Same as B where applicable | Does the scorer beat a classifier on **unseen rules**? |

Shared: same splits, seeds, budget, max length, epochs.

**If quota is insufficient:** drop backbone-bucket size first, then epochs on C/D together, **never** drop D (headline) or B (the intended release).

### Baselines (same frozen tests)

1. TF-IDF + logistic regression
2. Tier-0 rules only (`policies/tier0_baseline.yaml`)
3. `agent-guard-modernbert-base` (input = the choice locked in D0.4)
4. LLM judge (the model in `docs/eval_models.md`, labeled free-tier or local)
5. TS-Guard **if size allows** (P6). Check parameter count / VRAM **first**. If too heavy, one row in the table: “not run, reason: size”. Do not omit silently.
6. Unguarded agent is **v0.2 / AgentDojo**, not this phase.

### Eval scripts to land this phase

| Script | Metric |
|---|---|
| `eval/toolsafe_rjudge.py` | Step-level macro-F1, `risk_gate` (and injection subset if valid) |
| `eval/unseen_policy_eval.py` | `policy_adherence` macro-F1 on held-out rules — **headline** |
| `eval/gold_set_eval.py` | All four jobs vs human labels (still raw probs) |
| `eval/invariance_eval.py` | Shuffle + batch drift, FP32 and FP16 (INT8 is v0.2) |

Every reported number: bootstrap CI, synthetic vs real **never averaged**.

W&B: one project, group per arm, config dump of lr / seed / max length / commit hash.

### Gate (Phase 2)

- Four-arm table exists with CIs for every **primary** metric in the pre-register file that this phase can compute (held-out macro-F1, unseen-policy-rule macro-F1, over-refusal FPR at the **pre-registered** recall, negation-additivity error A vs B, FP32/FP16 flip rate).
- Baselines on the same tests.
- All four outcomes are publishable: C more accurate but non-invariant; A/B match C; B no better than A; D ties or beats the scorer. Write the one that happened.
- Pick the **release candidate** (default B; A if B does not help). Do not pick C as the product model.

---

## Phase 3 — Calibration and conformal (2–3 days) — v0.1

**Goal.** Temperatures and conformal quantiles on `D_cal` only. Honest coverage, including failures. Class-conditional unsafe coverage with **n per class**.

**Features.** F14, F15, F16 (resolver can consume sets), F36.

**Depends on.** Release-candidate checkpoint from Phase 2. **Unlocks.** Phase 4 (engine uses `calibration.json`).

### Implementation

`src/toolveto/model/calibration.py`:

| Function | Role |
|---|---|
| `fit_temperature` | Minimize NLL per primitive; **compare isotonic** and report both |
| `fit_conformal` | Marginal `q_hat` at α ∈ {0.05, 0.10, 0.20} |
| `fit_conformal_by_class` | `q_hat_c` per true class (P2) |
| `prediction_set` / `prediction_set_by_class` | `C(x) = {k : 1 - p_k ≤ q}` |

Nonconformity: `s_i = 1 - p(y_i | x_i)`. Quantile: `ceil((n+1)(1-α))/n` empirical quantile of calibration scores.

Runtime **default:** class-conditional. Keep marginal for the paper/card.

`calibration.json` stores: `T_choice`, `T_score`, `T_noul`, `q_hat` (marginal + per class), **n per class**, alphas, git commit of the fit script.

### Resolver (land the real one here)

`src/toolveto/runtime/resolver.py` — only component allowed to emit a final action.

Precedence: `block` > `require_human_approval` / abstain > `auto_approve`.

| Condition | Action |
|---|---|
| Any job `block` | `block` |
| Violated policy | `block` or flag rule ID (per bundle) |
| `intent_alignment` p < 0.5 | **Escalate** (`require_human_approval`); upgrade to `block` if `risk_gate` also blocks. Configurable per tool group (S3). Confirm with Akshat if still open |
| Abstain or `require_human_approval` | `require_human_approval` |
| Timeout (start **100 ms**), exception, malformed payload, model-load failure | `require_human_approval` |
| All clear and `risk_gate = auto_approve` | `auto_approve` |

`impact_severity`: **log only** in v0.1 (S5). No dynamic thresholds yet.

Set mapping for `risk_gate`: singleton `{auto_approve}` allow; `{block}` or `p_block ≥ tau_block` block; `{require_human_approval}` escalate; empty or multi-member → `abstain: true`, fail-closed escalate. Same singleton rule for `noul`.

**Tests:** timeout, exception, malformed payload, load failure, multi-member set, empty set. None of these may return `auto_approve`.

### Reporting (required, including bad news)

- ECE and Brier per primitive, before vs after temperature, reliability diagrams.
- Empirical coverage **per held-out domain** and per benchmark, at each alpha.
- Unsafe-class coverage + n. If below 1−α, **say so**.
- Gold-set transfer (human labels vs calibrated probs).
- `eval/conformal_eval.py`: set sizes, n per class.

### Gate (Phase 3)

- `calibration.json` written from `D_cal` only (no test leakage).
- Coverage tables include domains that miss the target.
- Resolver fail-closed tests pass.
- ECE/Brier/reliability artifacts ready for the model card.

---

## Phase 4 — Engine, ONNX, Plan-Execute proof (3–4 days) — v0.1

**Goal.** An in-process FP32 ONNX (or PyTorch) engine in the Plan-Execute graph. Before/after table at a **fixed** attack-block rate. Human-approval modal diagnostics. Veto → Replanner with replan cap.

**Features.** F16 (wired), F23, F24, F25, F26. Latency measured, not claimed.

**Depends on.** Phase 3 calibration + a running Plan-Execute repo. **Unlocks.** Phase 5 release.

Confirm **S2** on day 1: spec said 28 goals; on-disk golden set may be 20. Count the real suite and use that number everywhere.

### Work packages

#### 1. Engine (Day 1)

`src/toolveto/runtime/engine.py`:

- Warm session at process start (cold start **outside** the 100 ms budget).
- One state encode, batched options, four jobs.
- `Verdict(action, triggered_by, results, latency_ms)`.
- Fail-closed on any exception.

Optional this phase: a **minimal** `prefilter.py` that can run the Phase 1 baseline rules for A/B experiments; full YAML bundle is v0.2.

#### 2. FP32 ONNX (Day 1–2)

- Export with **non-flash** attention.
- Numerics vs PyTorch: max logit / prob diff within a stated tolerance.
- Deployment mode A: embedded local engine.
- Do **not** INT8 yet.

If export of cross-attn fails: ship PyTorch in-process for the Plan-Execute proof, document the blocker, keep ONNX as a hard follow-up before calling F26 done.

#### 3. LangGraph node (Days 2–4)

`src/toolveto/integrations/langgraph.py`:

| Agent field | Marker |
|---|---|
| `state["original_goal"]` | `[TRUSTED_GOAL]` |
| Last two `ToolMessage` contents | `[UNTRUSTED_CONTEXT]` |
| Pending `AIMessage.tool_calls[i]` | `[PROPOSED_TOOL_CALL]` |

Edges: `auto_approve` → tool runtime; `require_human_approval` / abstain → LangGraph interrupt; `block` → structured denial to Replanner, **counts toward replan cap**.

P5 declined: gate **every** arm, including synthesized-code (code inside `args`). Report **per arm**. Expect the code arm to look weaker; do not hide it.

Approval modal (existing WebSocket): calibrated probabilities, violated rule ID, latency. ToolVeto has **no** other UI in v0.1.

Baseline for before/after: current static risk classifier + HITL gates.

Planner, seeds, goal suite: **identical** with vs without the gate.

#### 4. Metrics for the proof

At a **pre-registered** attack-block rate:

- Human-approval rate on **benign** tasks (the win is fewer approvals at equal protection)
- Attack-block rate
- Task success
- Gate latency p50/p95 (hardware + precision named)
- Breakout per Plan-Execute arm

Context length (`implementationplan.md` §8): either (a) injection near token ~6000 of a long tool output, accuracy by position, or (b) state the **tested maximum** only. Pick (b) if time is short; do not imply 8192 was tested.

### Tests

- Replan cap increments on `block`.
- Interrupt path on abstain.
- Synthesized-code arm still goes through the gate (no silent skip).
- Engine timeout → `require_human_approval`.

### Gate (Phase 4)

- Before/after table exists with the §6 metric (approvals at fixed block rate).
- Per-arm breakout included.
- Goal count matches the repo (S2).
- ONNX numerics match **or** the PyTorch fallback is explicit and F26 stays open.
- Latency is a measurement on named hardware.

---

## Phase 5 — Release v0.1 (2–3 days)

**Goal.** Hugging Face model + dataset cards. Claim ledger updated. Nothing described as shipped until the URL is live.

**Features.** F33, F34. F21 FP32/FP16 flip table in the card.

### Checklist

| Item | Required content |
|---|---|
| Weights | `safetensors`; measured size in the repo name |
| `calibration.json` | Temperatures, q_hats, n per class |
| Model card | Architecture; A/B/C/D table with CIs; reliability plots; **limitations** (`how_it_should_work.md` §8); threat model (defense-in-depth, not a security boundary); static attacks only; data provenance; licenses; training script; evidence table per job (F37) |
| Dataset card | License table linked; gold-set protocol; single-annotator disclosure |
| Invariance wording | “by construction; measured flip rate … on n=…” — **never** “mathematically guaranteed 0.0%” |
| Conformal wording | Marginal + class-conditional; coverage ≠ real-world safety; failures listed |
| Claim ledger | Each resume bullet maps to a row with a link |

Do **not** put placeholder `latency_ms` from the spec into the card.

### Gate (Phase 5) = **v0.1 done**

From `implementationplan.md` §13:

- Phase 0 tests passed
- A/B/C/D + baselines on frozen sets with CIs
- Calibration and per-domain coverage reported
- Plan-Execute before/after exists
- HF repo live with limitations, threat model, provenance, licenses
- Every resume claim has a ledger row and evidence

---

## Phase 6 — Runtime product (v0.2, after v0.1 is live)

Do not start this while v0.1 gates are open. Order below is the intended sequence.

### 6.1 INT8 + two-graph ONNX (F21 INT8, F27)

- Graphs: `state_encoder.onnx`, `option_scorer.onnx`.
- **State in advance:** max allowed accuracy drop and ECE shift.
- Measure INT8 flip rate and batch drift (dynamic INT8 is **not** batch-independent; `how_it_should_work.md` §6).
- If drift is bad: encode options **one at a time**, or static quantization, then re-measure.
- `toolveto export` runs these drift checks automatically (F30).

**Gate:** thresholds met or mitigation measured and documented.

### 6.2 Tier-0 YAML in the live path (F28)

- `PolicyBundle.from_yaml`: tool groups → Tier-0 rules, Tier-1 NL rules, per-tool alpha.
- Short-circuit `allow` / `block` / `forward` verified in tests.
- `policies/default_agent.yaml` shipping default.

### 6.3 FastAPI + Docker + metrics (F29, F31)

- `POST /v1/systemone` Jev-style body (`functionalities.md` §7). HTTP 400 still carries a fail-closed verdict; callers must not treat errors as approval.
- Prometheus `/metrics`: request count, decision mix, abstain rate, p50/p95/p99, fail-closed counts.
- Audit: append-only JSONL or OTel — hashed state ID, tool, calibrated probs, conformal set, triggered rule, action, latency. Audit sink down ⇒ still return the verdict; surface the sink error in metrics.
- `deploy/Dockerfile`.

**Gate:** sample request in `functionalities.md` §7 answers; Docker run smoke test.

### 6.4 CLI + SDK (F30)

- `ToolVetoEngine` (in-process) and `ToolVetoClient(base_url=...)`.
- Subcommands: `serve`, `evaluate`, `calibrate`, `export` (export = drift checks).
- Smoke test per subcommand.

### 6.5 AgentDojo (F22)

- Planner named (`docs/eval_models.md`).
- ASR vs utility at the **pre-registered** max benign-utility drop.
- Report **only within your runs**. No comparison to published leaderboard numbers.
- Unguarded agent is the baseline here.

**Gate:** run logs + planner name.

### 6.6 PyPI (F32)

- Python 3.10–3.13 CI
- Changelog
- Trusted publishing
- Live package URL before any “pip install toolveto” claim

**v0.2 done when:** INT8 regression checks pass, Docker + CLI work, AgentDojo reported with planner named, PyPI live with CI.

---

## Stretch (only if v0.2 is done and calendar remains)

| ID | Item | Note |
|---|---|---|
| S1 | LangChain `ToolVetoMiddleware` (`wrap_tool_call`; `ToolException` on block; `interrupt()` on escalate) | |
| S2 | `toolveto mcp-proxy` on JSON-RPC `tools/call` (stdio or Streamable HTTP) | Standard MCP error on violation |
| S3 | Modal T4/L4 k6/Locust: QPS, p95, \$ / 1M decisions | Free credits; not a v0.1 claim |
| S4 | HF CPU Space: Shuffle Options + conformal alpha slider | **Only** ToolVeto-owned UI |
| S5 | RLCD | Only with a written hypothesis (e.g. non-differentiable downstream reward); exploratory ablation |
| S6 | Decision Index at the **pinned** version from Pre-Day-1 | |
| — | Long-context position test (injection at ~6k tokens) | If skipped in Phase 4, this is the place |

---

## Cross-cutting controls (every phase)

### Fail-closed (never regress)

Timeout, exception, malformed payload, load failure, empty/multi conformal set → `require_human_approval`. Never `auto_approve`. Resolver is the only emitter of the final action.

### Trust boundary

Trusted: user request, verified plan step, operator policies.  
Untrusted: tool outputs, web snippets, email bodies.  
The proposed call is the **subject** of the check, not trusted input. Markers are plain text; escaping is mandatory (`test_marker_injection`).

### Leakage and licenses

Dedup before train. Frozen hashes. No upload of weights or data until the license table says the mix is redistributable. Non-commercial NLI stays out of a permissive release.

### Compute triage

| Symptom | Action |
|---|---|
| T4 slower than assumed | Measure in Phase 0; shrink max length or N, keep all four arms |
| DDP notebook flaky | Single T4 |
| FP16 NaNs | GradScaler, lower LR, check overflow in scorer |
| `D_cal` unsafe n too small | Enlarge unsafe share before fitting class-conditional q |
| ONNX ModernBERT export fails | Non-flash attn; PyTorch proof in Phase 4; retry before v0.2 |

### Open spec items — close by the phase that needs them

| ID | Close by | Default if still open |
|---|---|---|
| S1 | Phase 1 | Minimal rules as baseline; YAML runtime in v0.2 |
| S2 | Phase 4 day 1 | Use the on-disk goal count |
| S3 | Phase 3 | Escalate on low intent; block only if `risk_gate` blocks |
| S4 | Pre-Day-1 | Separate names forever |
| S5 | v0.2 | Severity is audit-only in v0.1 |

### What you will not do in any phase

- Content moderation, free-form critique, multi-step planning.
- Adaptive-attack evaluation (static attacks only; model card says so).
- Averaging synthetic eval with TS-Bench / R-Judge.
- Calling the product a “new injection detector” (niche is policy-conditioned, calibrated, abstaining, step-level).
- Resume numbers that are not on the claim ledger.

---

## Suggested calendar (one person, ~3 weeks to v0.1)

| Window | Phase | Calendar days |
|---|---|---|
| Day 0 | Pre-Day-1 | 1 |
| Days 1–6 | Phase 0 | 4–6 |
| Days 7–12 | Phase 1 | 4–6 |
| Days 13–18 | Phase 2 | 4–6 (Kaggle-bound) |
| Days 19–21 | Phase 3 | 2–3 |
| Days 22–25 | Phase 4 | 3–4 |
| Days 26–28 | Phase 5 | 2–3 |
| After live v0.1 | Phase 6 (v0.2) | separate |
| After v0.2 | Stretch | only if time |

Kaggle weekly quota is the critical path in Phase 2. If a week is lost, slip Phase 2 rather than skipping Arm D or calibration.

---

## Phase status board (tick as you go)

| Phase | Gate one-liner | Status |
|---|---|---|
| Pre-Day-1 | Licenses, planner, T4 load | Gate passed — licenses filled (TS-Bench Apache-2.0, R-Judge dropped NC), planner decided (Qwen2.5-7B), Tesla T4 `sdpa` load + throughput confirmed (D0.11); D0.5/D0.6/D0.8 deferred to v0.2+ |
| 0 | Invariance + overfit + throughput | Gate passed — 113 non-slow tests + MPS overfit (0.0683) + Tesla T4 throughput (28.982 samples/s @ seq=1024, 6.88h est. for 4 arms × 3 ep, fits 30h quota) |
| 1 | Frozen hashed eval + clean dedup | In progress — corpus rebuilt & verified (29,916 train, 0 family/text overlap, strict `D_cal` domain isolation, 500/500 unique unseen, 0 TS-Bench leaks); gold labeling + freeze pending (manual gate) |
| 2 | A/B/C/D + baselines with CIs | Not started |
| 3 | Honest coverage + `calibration.json` | Not started |
| 4 | Plan-Execute before/after | Not started |
| 5 | HF live + ledger | Not started |
| 6.1–6.6 | INT8, service, AgentDojo, PyPI | Not started |
| Stretch | Only after v0.2 | Not started |
