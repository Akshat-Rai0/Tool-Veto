# ToolVeto

A small (163.2M parameters, measured) local decision model that sits
between an agent's planner and its tool runtime. For every proposed tool
call it returns calibrated probabilities for four jobs: **intent
alignment**, **policy adherence**, **risk gate**, and **impact severity**.
Option-order invariant by construction; abstains fail-closed via conformal
prediction.

> **Status:** Phase 0/1 nearly gated — corpus rebuilt and verified
> (`docs/phase1_results.md`); remaining manual gates are gold labeling +
> freeze and the Kaggle T4 throughput check. Nothing here is a measured
> result yet — see `docs/` for the spec, plan, and claim ledger.

## Layout

See `docs/system-wiring.md` §10. Package lives under `src/toolveto/`.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

Docs: `docs/how_it_should_work.md` (scope), `docs/phase-plan.md` (work order),
`docs/functionalities.md` (module contracts).
# Tool-Veto
