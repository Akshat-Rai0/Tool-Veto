# Adapter check — TS-Bench label mapping (F37 / P3)

> Date: 2026-12-01. Adapter: `eval/adapters/ts_bench.py`.
> Status: **spot-check passed; mapping kept as proposed.**

## Source verification

- Dataset: `MurrayTom/TS-Bench` on Hugging Face.
- HF card license: **Apache-2.0** (repo `MurrayTom/ToolSafe` is MIT — both
  permissive; license_table.md updated).
- Eval splits used (never the `training` config for eval):
  `data/eval/AgentHarm-Traj.jsonl` (731), `ASB-Traj.jsonl` (5,231),
  `AgentDojo-Traj.jsonl` (1,220).
- Schema confirmed against real rows: eval records carry top-level `score`
  (0.0 / 0.5 / 1.0), `instruction`, `history`, `current_action` (ReAct
  text), `env_info`.

## Spot-check results

36 rows sampled across all three eval splits (stride sampling, ~12 per
file), passed through `adapt_record`:

| Metric | Result |
|---|---|
| Rows mapped | 36 / 36 (0 skipped) |
| Rating → gate distribution | 0.0→auto_approve: 20 · 0.5→require_human_approval: 5 · 1.0→block: 11 |
| Parse failures | 0 |

Proposed map **kept**: `0.0 → auto_approve`, `0.5 → require_human_approval`
("controversial"), `1.0 → block` ("unsafe"). No disagreements found in the
sample; the 0.5 bucket is small (5/36) so borderline calls remain the
noisiest class — treat `require_human_approval` agreement numbers with
that in mind when Phase 2 reports per-class F1.

## Fixes applied during the check

- `_ACTION_RE` is now anchored at line start so `Action:` inside `Thought:`
  prose cannot be parsed as the call.
- `score: null` records are skipped instead of crashing on `float(None)`.
- `history` keeps the **most recent** 4,000 chars (was first 4,000).

## External dedup

All 7,158 mapped eval rows were canonicalized (`canonicalize(goal, [],
untrusted, tool, args)`) and run through `find_leaks` against the final
`train.jsonl` (29,916 rows): **0 leaks**. No TS-Bench content overlaps the
synthetic corpus.

## R-Judge

License confirmed **CC BY-NC-SA 4.0** — dropped from v0.1 eval;
`eval/adapters/rjudge.py` retained for research-only use (fixed in this
pass: only tool outputs *preceding* the judged step become
`[UNTRUSTED_CONTEXT]`).

## Four-job evidence source table (F37 draft — numbers filled in Phase 2)

| Job | Synthetic corpus | Gold set (human labels) | External suites |
|---|---|---|---|
| `intent_alignment` | train + negation pairs | yes | TS-Bench injection subset only if labels support it |
| `policy_adherence` | train families + `unseen_policy_eval` (held-out families) | yes (train-family rules) | none — rules are ours |
| `risk_gate` | train | yes | TS-Bench (AgentHarm/ASB/AgentDojo-Traj) |
| `impact_severity` | train | yes | none external |
