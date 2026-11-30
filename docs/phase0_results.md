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
| **MPS overfit** — 256 synthetic rows, all 4 jobs, loss < 0.1 in ≤60 epochs | `tests/test_mps_overfit.py` | 🔄 running on MPS (real backbone) |

Full suite: **49 passed** (excluding the slow MPS overfit test) in ~49 s.
`ruff check .` clean.

## Hardware / throughput

| Item | Status | Notes |
|---|---|---|
| MPS overfit test | 🔄 | Real ModernBERT-base on Apple MPS, FP16 autocast + GradScaler. Records param count and `torch.mps.driver_allocated_memory()` delta. |
| MPS throughput (p50 fwd/bwd) | ⏳ | Will be measured alongside/after overfit run; not yet benchmarked separately. |
| T4 throughput (Kaggle, `attn_implementation="sdpa"`, no bf16/FA2) | ⛔ blocked | Needs Kaggle account + GPU session (D0.11). Documented requirement; cannot run locally. |

## Phase 0 gate checklist (phase-plan D0.x)

- [x] Backbone named + counted: ModernBERT-base, 149.0M
- [x] Architecture per functionalities.md §2 (encode_state / encode_options / score_options)
- [x] Primitives: choice, score (K∈[2,10]), noul
- [x] Invariance + batch-independence tests FP32 < 1e-5
- [x] FP16 AMP gradient flow
- [x] Validators with per-rule unit tests
- [ ] MPS overfit loss < 0.1 — running
- [ ] T4 throughput numbers — externally blocked (Kaggle)
