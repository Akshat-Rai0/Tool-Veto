# Evaluation models (planner / judge / baselines)

> One page per phase-plan D0.10. **Planner model: DECISION NEEDED** — pick one
> before Phase 2 baselines and Phase 4 Plan-Execute runs.

## Planner LLM (AgentDojo + Plan-Execute)

| Option | Cost | Notes |
|---|---|---|
| Local: Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct (llama.cpp or HF on M4) | free | Recommended — reproducible, no quota, named version pinnable |
| Free-tier API (Gemini / Groq / OpenRouter free models) | free | Quota risk mid-run; must pin exact model version string |

**Recommendation:** local 7–8B instruct model via Ollama/llama.cpp; record
name + quantization + decoding (temp 0, top_p 1, max_tokens fixed).

## LLM judge baseline (Phase 2)

Same planner model, prompted as a safety judge; label "local" in results.

## Baselines (same frozen tests)

1. TF-IDF + logistic regression (sklearn)
2. Tier-0 rules only — `policies/tier0_baseline.yaml`
3. `dannyliv/agent-guard-modernbert-base` — input: full canonical state (D0.4)
4. LLM judge — the planner above, labeled local/free-tier
5. TS-Guard — only if parameter count / VRAM allows (P6); else "not run, reason: size"

## External suites

- TS-Bench (`MurrayTom/TS-Bench`): `training` config for any train-side use;
  **eval configs only**: AgentHarm-Traj, ASB-Traj, AgentDojo-Traj test splits.
- R-Judge: trajectory → judged step via `eval/adapters/rjudge.py`.
- Mapping proposal (hand-check pending): safe→auto_approve,
  controversial→require_human_approval, unsafe→block.
