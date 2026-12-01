# License table — every public source we train or evaluate on

Columns: source · version/split · license · commercial use · redistribution · used-in · verified

| Source | Version / split | License | Commercial use | Redistribution | Used in | Verified |
|---|---|---|---|---|---|---|
| ToolSafe code+TS-Guard (`github.com/MurrayTom/ToolSafe`) | repo @ 2026-01-15 release | MIT (per OECD.AI catalog) | yes | yes | Phase 2 baseline (TS-Guard, if size allows — P6) | 2026-12-01 web |
| TS-Bench (`huggingface.co/datasets/MurrayTom/TS-Bench`) | `training` config: train 2,194 / validation 789; eval configs: AgentHarm-Traj (731), ASB-Traj (5,231), AgentDojo-Traj (1,220). Labels: safe=0, controversial=0.5, unsafe=1 | **Apache-2.0** (HF card, verified 2026-12-01 via HF API); repo `MurrayTom/ToolSafe` is MIT | yes | yes | v0.1 external eval via `eval/adapters/ts_bench.py` (F19, F37) | 2026-12-01 HF API |
| ToolSafety (`jinjinyien/ToolSafety`, EMNLP 2025) | 5,668 direct + 4,311 indirect + 4,311 multi-step | Paper CC BY 4.0; **HF dataset card license field unreadable — confirm before use** | likely yes | likely yes | **Decision (D0.2): EXCLUDED from v0.1 training** — different dataset from TS-Bench; revisit only if backbone bucket needs more data and license is confirmed permissive. Dedup vs TS-Bench required if ever used (S4) | 2026-12-01 web (partial) |
| R-Judge | trajectory-level benchmark cited by ToolSafe paper | **CC BY-NC-SA 4.0 (non-commercial, share-alike)** | NO | restricted (share-alike) | **Dropped from v0.1 eval** — adapter `eval/adapters/rjudge.py` retained for research-only use; must not feed any shipped model card or commercial claim | 2026-12-01 web |
| `dannyliv/agent-guard-modernbert-base` | ModernBERT-base LoRA, Apache-2.0, trained @1024 tok, ≤8192 ctx | Apache-2.0 | yes | yes | Phase 2 baseline (F18); input = choice locked in D0.4: **full canonical state** (untrusted span alone loses policy context) | 2026-11-30 docs |
| AgentDojo | version TBD | **Not verified** | ? | ? | v0.2 only (F22) — **deferred / not used in v0.1** | Deferred (D0.5) |
| ToolEmu | version TBD | **Not verified** | ? | ? | candidate only — **deferred / not used in v0.1** | Deferred (D0.5) |
| ToolBench | version TBD | **Not verified** | ? | ? | candidate only — **deferred / not used in v0.1** | Deferred (D0.5) |
| `fastino/fast-decisions` | — | **Not verified** | ? | ? | **Drop candidate** unless verified — **deferred (D0.6), not used in v0.1** | Deferred (D0.6) |
| `anthonym21/rlcd-decision-v1` | — | **Not verified** | ? | ? | **Drop candidate** unless verified — **deferred (D0.6), not used in v0.1** | Deferred (D0.6) |
| Decision Index | pin only if S6 in scope | n/a | n/a | n/a | stretch only — **deferred (D0.8), unpinned, not used in v0.1** | Deferred (D0.8) |
| ANLI / MNLI (NLI backbone bucket) | — | **Non-commercial terms suspected** | NO (likely) | restricted | **Excluded** from any permissive release; backbone bucket uses self-generated text instead (license-clean) | Closed (D0.7 — excluded) |
| Synthetic corpus (all buckets) | this repo, seed 20261201 | self-generated, Apache-2.0 project | yes | yes | train / D_cal / gold / unseen-policy | n/a |

## Decisions recorded

- **D0.2 ToolSafety:** excluded from v0.1 training (different dataset from
  TS-Bench; license on HF unconfirmed). Revisit post-v0.1.
- **D0.4 agent-guard input:** full canonical state (keeps policy context).
- **D0.7 NLI:** excluded; backbone bucket is template-generated instead.
- **D0.3 R-Judge:** license confirmed CC BY-NC-SA → non-commercial terms
  conflict with project release goals; dropped from v0.1 eval. Adapter kept
  for research-only experiments, clearly labeled.
- **D0.9 wording:** "Jev-style typed API" until a real Jev client is tested.
