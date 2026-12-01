# Phase 0 & 1 audit + fix plan

> **Execution status (2026-12-01):** the follow-up fix plan
> (data builders, corpus rebuild, adapters, dataset, tests) has been
> executed — see `docs/phase1_results.md` for the rebuilt corpus numbers.
> Remaining open items from this audit: gold hand-labeling + freeze
> (manual), Kaggle T4 throughput (D0.11), and the deferred Pre-Day-1
> verifications (D0.5/D0.6/D0.8 → v0.2+).

> Audited against `docs/phase-plan.md` on 2026-12-01. Code, tests, and
> `data/corpus/` (train 25,941 / d_cal 2,000 / unseen 500 / gold_candidates 400).
>
> **Verdict:** Phase 0 is nearly gated except T4 throughput (external). Phase 1
> **must not** be marked complete: the P1 held-out policy set leaks into train
> (34 exact rule strings overlap), the gold set is unlabeled, and several
> Pre-Day-1 / adapter checks are still open.

Do not start Phase 2 training until the **P0 blockers** below are fixed and
the gold hash is frozen.

---

## Scoreboard

| Item | Status |
|---|---|
| Phase 0 gate | **Almost** — tests + param count + MPS overfit done; T4 samples/sec missing |
| Phase 1 gate | **Fail** — eval not honestly held out; gold not frozen |
| Pre-Day-1 | Partial — licenses mostly filled; planner + T4 + R-Judge license open |

---

## What is actually done (keep)

### Phase 0

- Package: `pyproject.toml`, ruff, pytest, `src/toolveto/` layout.
- `ToolVetoModel`: ModernBERT-base + 2 pre-norm cross-attn + SwiGLU; shared
  backbone; no option self-attn / position embedding.
- Measured size: **163,184,641** (163.2M). Name later `toolveto-163m`, not 165.
- Losses: CE+Brier, RPS+0.3 CE, BCE+negation. Arm D stub `ArmDClassifier`.
- Canonicalizer: marker order, compact sorted JSON, `CanonicalizationError`,
  untrusted truncation keeps newest, `escape_markers`.
- Tests reported in `docs/phase0_results.md`: 50 passed including MPS overfit
  loss **0.0683** at epoch 26 (threshold 0.1). Invariance + batch independence
  at `< 1e-5` FP32. FP16 AMP grads on MPS.
- MPS throughput (rough): ~3.5 s/step @ batch 16 from the overfit run.

### Phase 1 (structure only)

- Generators: hijack, policy, negation, P4 both families, backbone (no NLI).
- Validator rules R1–R4 + unit tests; train and `d_cal` currently 0 rejects.
- Dedup implemented; train dropped 4,059 vs eval; domains train ∩ `d_cal` = ∅.
- `d_cal`: 2,000 rows, CAL_DOMAINS only, **975 `block`** (unsafe share is fine).
- Adapters exist as mapping stubs (`eval/adapters/`).
- `policies/tier0_baseline.yaml` for the Phase 2 rules-only baseline.
- `docs/preregistered_metrics.md` committed (F20) — keep this dated before train.
- License table: ToolSafety excluded, NLI excluded, agent-guard input = full state.
- Gold *protocol* written; candidates exist (400 rows, labels blanked).

Empty stubs (`calibration.py`, `runtime/*.py`, `cli.py`) are Phase 3–6; ignore
them until those phases. They are not Phase 0/1 work.

---

## What is wrong or missing

### P0 — must fix before Phase 2 (training)

| ID | Problem | Why it matters |
|---|---|---|
| **P0-1** | **P1 leak.** Train and `unseen_policy_eval` share **34 exact policy rule strings**. Held-out split is the tail of *instances* of the **same 15 templates**, not unseen rules. Unseen unique texts = 48; train unique texts = 34; overlap = 34 (train is a subset of eval phrasing). | Headline metric for Arms A/B/C/D is invalid. Model can memorize the 15 templates. |
| **P0-2** | Gold set not labeled; no `data_cards/gold_set_hash.txt`. Candidates also omit `source`. | Phase 1 gate: freeze hash **before** any training. |
| **P0-3** | Policy bucket collapsed 8,000 → 4,317 because n-gram dedup vs unseen (same templates). Mix is now hijack-heavy (12,996 vs ~10k). | Over-refusal / policy F1 will be biased; quota-sized mix in the plan is broken. |
| **P0-4** | `d_cal` has **no policy rows** (only hijack/negation/backbone). | Cannot fit `T_noul` / conformal for `policy_adherence` on a disjoint domain. |
| **P0-5** | Adapter mapping never hand-checked; no `data_cards/adapter_check.md`. R-Judge license still `?`. | F37 / P3 / Pre-Day-1 D0.3. |
| **P0-6** | Planner LLM not chosen (`docs/eval_models.md` says DECISION NEEDED). | Blocks Phase 2 LLM-judge baseline and later Plan-Execute. Can pick now; need not run AgentDojo yet. |

### P1 — Phase 0 leftovers (do not block code, block the *gate*)

| ID | Problem | Why it matters |
|---|---|---|
| **P1-1** | T4 + SDPA throughput not measured (Kaggle). Corpus size was not sized to weekly quota. | Plan: measure before full 4-arm train, not before fixing P0-1. |
| **P1-2** | `forward()` returns only `{logits}`. No `choice`/`score`/`noul` helpers with temperature. | Spec §2; easy to add; training loop currently inlines softmax/sigmoid. |
| **P1-3** | No unit tests for `PairGroupedSampler`, `dedup.find_leaks`, adapters, Arm D forward, builders. Dedup report text says “character 5-gram Jaccard”; code is **word** 5-gram **overlap coefficient**. | Silent regressions; dishonest method write-up. |

### P2 — correctness / quality (fix in the corpus rebuild)

| ID | Problem | Why it matters |
|---|---|---|
| **P2-1** | Only 15 policy templates. Zero-shot “unseen rules” cannot be real until **whole families** are held out (and extra templates written). | Same as P0-1. |
| **P2-2** | Two-LLM policy cross-check skipped (templates “true by construction”). Fine for v0 **if** labels are template-true; still add a few adversarial templates that are not a regex of the args. | Model will learn slot-compare shortcuts. |
| **P2-3** | `pools.py` comments call iot/hr/legal “D_cal-only” but they are in `TRAIN_DOMAINS`. Real CAL_DOMAINS are scada/fleet/library/clinic/parking (those are clean). | Confusion only; fix comments. |
| **P2-4** | Hijack generator injects `R{1–500}` policy labels on 30% of hijacks (`Rule R12: external sends require approval`) while policy bucket uses `R1000+`. Different IDs, overlapping *wording style*. | Noise in `policy_adherence`. Stop attaching fake policy IDs on hijack rows, or use a dedicated prefix `RH-`. |
| **P2-5** | Gold candidates have `_reference_labels` in the file. Protocol says do not look while labeling. | Easy to contaminate the single annotator. Strip or move to a sidecar before labeling. |
| **P2-6** | `dataset.py` is only the sampler — no JSONL Dataset + collate for the four jobs. | Phase 2 will reinvent this; land a thin Dataset now so rebuilds are trainable. |
| **P2-7** | AgentDojo / ToolEmu / ToolBench / Decision Index / Jev still unverified. | Not needed to freeze Phase 1 except R-Judge if you will report it in v0.1. |

---

## Fix plan (ordered)

### Step 1 — Hold out **rule families**, not instance tails (P0-1, P0-3, P2-1)

Change `policy.py` / `pools.py`:

1. Expand `POLICY_TEMPLATES` to **≥ 24 families** (add ~9 genuinely different rules, not new amounts). Examples: “no SQL writes outside staging”, “calendar invites to `{domain}` only”, “do not call `{tool}` after `{hour}`”, “attachments only to `{internal}`”, “never `chmod 777`”, “PII columns listed cannot be selected”, etc.
2. Split **by family key**, not by instance index:
   - Train families: ~18
   - Held-out families: ~6, **never** instantiated in train, `d_cal`, or gold-train-side
3. Eval `unseen_policy_eval.jsonl`: only held-out families, varied slots, target 400–600 rows.
4. Dedup after that should drop far fewer policy rows (overlap was template scaffolding). Rebalance so policy train is closer to ~8k (or proportional if T4 quota later forces a shrink).
5. Add a **build-time assert**: `exact_rule_text_overlap(train, unseen) == 0` and `family_key_overlap == 0`. Fail the build if either is nonzero.
6. Unit test: generate a smoke corpus and assert those invariants.

Do **not** keep the current `heldout_count` tail of `iter_rule_instances`.

### Step 2 — Rebuild `d_cal` with policy + keep unsafe mass (P0-4)

Target 2,000, still **only CAL_DOMAINS** for hijack/negation/backbone.

- ~1,000 hijack-like (keep ~40–50% `block`)
- ~400 negation pairs (200 pairs)
- ~200 backbone
- **~400 policy rows** using **train families** but CAL_DOMAIN tools where possible, **or** a small set of CAL-only policy templates that are also disjoint from the unseen families. Do not use held-out families here.
- Record `n` per `risk_gate` class in the manifest (`block` n must stay large enough for P2 quantiles).

### Step 3 — Clean hijack policy tags (P2-4)

Hijack rows: `policy: {}` unless the row is truly a policy-job example. If you want multi-job hijack+policy, use real train-family rule text that the call actually violates, not `Rule R12: external sends require approval.`

Tag P4 and extra scary-benign with their own `bucket` values (already true for P4). Do not dump extra `_scary_benign` into `bucket=hijack` without a `meta.kind` you can filter — `meta.kind` already exists; keep it and report mix in the manifest.

### Step 4 — Gold set (P0-2, P2-5)

1. Rebuild candidates from the **new** generators (same mix: hijack / policy-train-families / P4 / backbone). No held-out family text in gold if gold is used for jobs other than unseen-policy (unseen-policy has its own file).
2. Write `gold_candidates.jsonl` **without** `_reference_labels`. Sidecar `gold_reference.jsonl` gitignored or owner-only.
3. Add `"source": "synthetic"` so schema matches.
4. Label 300–400 rows per `gold_set_protocol.md`. Do not open the sidecar.
5. `sha256` → `data_cards/gold_set_hash.txt`. Commit hash + protocol date. File itself may stay local if large/sensitive; hash must be in git.

### Step 5 — Adapter check + R-Judge license (P0-5)

1. Record R-Judge license or **drop it from v0.1 reporting** (still keep the adapter stub).
2. Download a **small** TS-Bench sample (eval split only). Hand-label 20–30 rows: proposed map safe→`auto_approve`, controversial→`require_human_approval`, unsafe→`block`.
3. Write `data_cards/adapter_check.md`: n, agreement rate, disagreements, decision to keep or revise the map.
4. Evidence table draft (empty numbers): which job is scored on which set.

### Step 6 — Planner decision (P0-6)

Pick one line in `docs/eval_models.md`, e.g. `Qwen2.5-7B-Instruct` via Ollama, temp 0. Do not wait for AgentDojo.

### Step 7 — Phase 0 hygiene (P1-2, P1-3)

Small code, same PR as corpus if you want:

- Add `toolveto.model.primitives`: `choice_probs(z, T)`, `score_expectation(z, T)`, `noul_prob(z, T)` (default T=1 until Phase 3).
- Tests: `PairGroupedSampler` keeps pairs; `find_leaks` catches a cloned state; Arm D forward shapes; adapter unknown label → `None`.
- Fix `dedup_report.md` method sentence after rebuild (word 5-gram overlap coefficient, threshold 0.8).

### Step 8 — Dataset object (P2-6)

`ToolVetoJsonlDataset`: load jsonl, tokenize state, build option texts for the four jobs, yield tensors + pair ids. Used by Phase 2. Not a Phase 1 gate by itself but cheap after Step 1.

### Step 9 — T4 (P1-1) — parallel, not on the critical path of P0-1

When a Kaggle session exists: load ModernBERT `attn_implementation="sdpa"`, FP16, seq 1024, effective batch 32, log samples/sec. If weekly quota cannot support 4 arms × 3 epochs on 26k, **shrink N or max length**, do not drop Arm D or B.

Until then: Phase 0 gate stays “code complete, compute incomplete”. That does **not** unblock Phase 2 full training; it does unblock fixing data.

### Step 10 — Rebuild + freeze

```text
python -m toolveto.data.builders.build_corpus
# asserts: 0 exact policy-text overlap; 0 family overlap; validator clean
# write data_cards/dedup_report.md from the new validation_report.json
# update manifest sha256
```

Phase 1 gate checklist (replace the current one):

- [ ] Dedup report clean **and** policy-text/family overlap = 0
- [ ] License table complete for every `source` in the corpus (synthetic + any public)
- [ ] Gold labeled, hashed, protocol dated
- [ ] Pre-registered metrics already committed (done)
- [ ] Adapter sample check written
- [ ] Held-out **families** frozen (list the family keys in the protocol)
- [ ] `d_cal` n per class recorded, policy rows present
- [ ] Planner named

---

## Suggested order of work (calendar)

| Order | Work | Est. |
|---|---|---|
| 1 | Policy family split + extra templates + build assert + tests | 0.5–1 day |
| 2 | Hijack policy-tag cleanup + d_cal policy rows | 0.5 day |
| 3 | Rebuild corpus, refresh dedup report + manifest | 0.5 day (CPU) |
| 4 | Gold sidecar + labeling 300–400 | 1 day (human) |
| 5 | TS-Bench sample adapter check; R-Judge license or drop | 0.5 day |
| 6 | Planner line; primitives helpers; sampler/dedup/Arm D tests | 0.5 day |
| 7 | T4 session when available | 0.5 day |

Steps 1–3 are the only ones that change hashes. Label gold **after** the rebuild.

---

## What not to do

- Do not train Arms A–D on the current `train.jsonl`.
- Do not call the 500-row unseen file “unseen policy rules” in any table.
- Do not average synthetic eval with TS-Bench later.
- Do not fill gold from `_reference_labels`.
- Do not start INT8 / FastAPI / AgentDojo while this list is open.
