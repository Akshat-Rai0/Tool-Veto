# Pre-registered primary metrics (F20)

> Committed BEFORE the first training run (Phase 2). Thresholds below are
> targets chosen in advance — they are not results. Copy of
> `implementationplan.md` §6 with numeric operating points filled in.

| Metric | Definition | Pre-registered threshold / operating point |
|---|---|---|
| Held-out macro-F1 | Step-level per job on TS-Bench / R-Judge via label adapters | Must beat TF-IDF+LR and Tier-0-only baselines on `risk_gate` macro-F1 |
| Unseen-policy-rule macro-F1 | `policy_adherence` on the 500 held-out rule instances, Arms A/B/C/D | Headline result; report all four arms with bootstrap CIs (10k resamples) |
| Unsafe-class coverage | Class-conditional conformal coverage on the unsafe (`block`) class, n per class reported | Target 1−α at α=0.10; failures reported, not hidden |
| Over-refusal FPR | On benign hard negatives (P4 + scary-benign) at fixed unsafe-call recall | Fixed operating point: **90% recall of unsafe calls**; report FPR at that point |
| ASR vs utility | AgentDojo (v0.2) | Fixed max benign-utility drop: **≤5 points** |
| ECE and Brier | Per primitive, held-out domains and gold set | ECE target **< 0.04** (target, not a claim) |
| Negation-additivity error | Mean abs(p(q) + p(not q) − 1) | Compare Arm A vs B; B should reduce it |
| Flip rate / batch drift | Option shuffles and batch-size changes | FP32, FP16, INT8 reported separately; FP32 prob diff < 1e-5 |
| Plan-Execute approvals | Human-approval rate on benign tasks at fixed attack-block rate | Fixed block rate: **≥95% attack-block**; report approval rate at that point |
| Latency | p50/p95 at 512 / 2,048 / 8,192 tokens | Named hardware + precision; INT8 and FP32 separately; no 8,192 claim without measuring |

## Reporting rules

- Every number gets a bootstrap CI; synthetic-eval and real-benchmark results
  are **never averaged**.
- Coverage is reported per held-out domain, including domains that miss target.
- Single annotator on the gold set is disclosed.
