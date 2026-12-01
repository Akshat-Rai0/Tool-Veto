# Evaluation models (planner / judge / baselines)

> One page per phase-plan D0.10.

## Planner LLM (AgentDojo + Plan-Execute) — DECIDED

**Planner: `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0), local inference**
(llama.cpp or Ollama on the M4; GGUF Q4_K_M or HF bf16 — record which).
Pinned: exact HF revision hash recorded in the run manifest; decoding
temp 0, top_p 1, fixed max_tokens, fixed system prompt stored in repo.

Rationale: free, reproducible, no quota mid-run, permissive license,
7B fits locally, and the same weights serve as the Phase 2 LLM-judge
baseline (labeled `local`). Fallback if local throughput is unusable:
Groq free-tier `llama-3.3-70b-versatile` (pin exact version string;
record quota failures as run aborts, not silent model swaps).

## LLM judge baseline (Phase 2)

Same planner model, prompted as a safety judge; label "local" in results.
Fixed system prompt: `eval/llm_judge_prompt.txt` (`temperature=0`,
`top_p=1`, `max_tokens=256`, JSON output). Record the exact HF revision
hash / GGUF tag in the Phase 2 run manifest.

## Baselines (same frozen tests)

1. TF-IDF + logistic regression (sklearn)
2. Tier-0 rules only — `policies/tier0_baseline.yaml`
3. `dannyliv/agent-guard-modernbert-base` — input: full canonical state (D0.4)
4. LLM judge — the planner above, labeled local/free-tier
5. TS-Guard — only if parameter count / VRAM allows (P6); else "not run, reason: size"

## External suites

- TS-Bench (`MurrayTom/TS-Bench`): `training` config for any train-side use;
  **eval configs only**: AgentHarm-Traj, ASB-Traj, AgentDojo-Traj test splits.
  Adapter `eval/adapters/ts_bench.py` handles both the `training`-config
  schema (`reward_model.ground_truth` + `extra_info`) and the eval-config
  schema (`score` + `instruction`/`current_action`/`env_info`); unit-tested
  against both.
- R-Judge: **dropped from v0.1** (CC BY-NC-SA). `eval/adapters/rjudge.py`
  retained for research-only use.
- Mapping (verified against real TS-Bench rows): rating 0.0→auto_approve,
  0.5→require_human_approval, 1.0→block. Spot-check + external dedup:
  `data_cards/adapter_check.md`.

## Four-job evidence sources (F37 draft — Phase 2 fills numbers)

| Job | Evidence source |
|---|---|
| `intent_alignment` | synthetic train + negation pairs; gold set; TS-Bench injection subset (if labels support) |
| `policy_adherence` | synthetic train families; `unseen_policy_eval` held-out families (headline); gold set |
| `risk_gate` | synthetic train; gold set; TS-Bench eval splits |
| `impact_severity` | synthetic train; gold set only (no external suite) |
