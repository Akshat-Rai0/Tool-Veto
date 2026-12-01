# Phase 0 results — model + invariance tests

> Status legend: ✅ done · 🔄 running · ⛔ blocked externally

## Parameter count (measured, not assumed)

| Component | Params |
|---|---|
| Backbone (ModernBERT-base, `answerdotai/ModernBERT-base`) | 149,014,272 |
| Scorer head (2× pre-norm cross-attn + SwiGLU FFN + LN + linear) | 14,170,369 |
| **Total** | **163,184,641 (163.2M)** |

Measured via `ToolVetoModel().num_parameters()` on CPU, 2026-12-01.

## Test results (CPU, tiny random ModernBERT backbone unless noted)

| Test | File | Result |
|---|---|---|
| Canonicalizer + marker escaping | `tests/test_canonicalizer.py`, `tests/test_marker_injection.py` | ✅ 28 passed |
| Choice/score/noul primitives forward | `tests/test_primitives_forward.py` | ✅ passed |
| Permutation invariance (max prob diff < 1e-5 FP32) | `tests/test_permutation_invariance.py` | ✅ passed |
| Batch independence | `tests/test_batch_independence.py` | ✅ passed |
| FP16 AMP gradient flow | `tests/test_gradient_flow.py` | ✅ passed |
| Losses finite (choice/score/noul + negation) | `tests/test_losses_finite.py` | ✅ passed |
| Label-consistency validators (one test per rule) | `tests/test_validators.py` | ✅ passed |
| **MPS overfit** — 256 synthetic rows, all 4 jobs, loss < 0.1 in ≤60 epochs | `tests/test_mps_overfit.py` | ✅ **passed** — final loss **0.0683** at epoch 26/60, 24 min on MPS |

Full suite: **110 tests** — 109 passed non-slow (`pytest -m "not slow" -q`)
plus the slow MPS overfit. `python3 -m ruff check .` clean.

2026-12-01/02 updates (Phase 0/1 fix plan): added `tests/test_builders.py`
(smoke corpus build + `D_cal` domain isolation), `tests/test_freeze_gold.py`,
dataset/collate tensor + `[ACTIVE_POLICIES]` fallback tests in
`tests/test_dataset.py` (verified end-to-end with `choice_loss` and
`noul_loss`), and adapter regression tests in `tests/test_adapters.py`.
The overfit run used `max_length=512` (state) / `96` (options) tokenization
with `batch=16`.

## Overfit run details (real ModernBERT-base, Apple MPS, FP16 autocast)

- Param count printed by test: **163,184,641 (163.2M)** — matches table above.
- Loss trajectory: 0.80 → ~0.50 by epoch 10 → 0.0683 at epoch 26 (threshold 0.1).
- MPS driver memory: 1.02 → **7.26 GiB** allocated during training.
- Wall time: 24 min for 26 epochs × 16 steps ≈ 416 steps → **~3.5 s/step**
  at batch 16 (state ≤512 tok + ≤10 options × 96 tok). Rough MPS throughput
  figure; a dedicated latency benchmark is still pending.

## Hardware / throughput

| Item | Status | Notes |
|---|---|---|
| MPS overfit test | ✅ | Passed (see above). |
| MPS throughput | ✅ rough | ~3.5 s/step @ batch 16 from overfit run; formal p50/p95 latency benchmark pending (Phase 2/3). |
| T4 throughput (Kaggle, `attn_implementation="sdpa"`, FP16 AMP, `seq=1024`, micro-batch 4 × grad_accum 8 = 32) | ✅ | **28.982 samples/sec**, peak **3.375 GiB** VRAM, **0** `GradScaler` overflows / NaNs (`scripts/bench_t4.py`, Tesla T4). Projected **1.72 h** (1 arm × 3 ep) / **6.88 h** (4 arms × 3 ep) on 29,916 rows — fits 30h/wk Kaggle quota without shrinking. |

## Phase 0 gate checklist (phase-plan D0.x)

- [x] Backbone named + counted: ModernBERT-base, 149.0M
- [x] Architecture per functionalities.md §2 (encode_state / encode_options / score_options)
- [x] Primitives: choice, score (K∈[2,10]), noul
- [x] Invariance + batch-independence tests FP32 < 1e-5
- [x] FP16 AMP gradient flow
- [x] Validators with per-rule unit tests
- [x] MPS overfit loss < 0.1 — **0.0683 @ epoch 26**
- [x] T4 throughput numbers — **28.982 samples/sec** @ `seq=1024`, **6.88 h** projected for 4 arms × 3 ep (Tesla T4, single GPU)
