# Phase 1 results — corpus build, dedup, and eval hygiene

> Status: corpus rebuilt and verified 2026-12-01 (post Phase 0/1 fix plan).
> Machine-readable detail: `data/corpus/manifest.json`,
> `data/validation_report.json`, `data_cards/dedup_report.md`.

## Corpus (seed 20261201)

| Split | Rows | Notes |
|---|---|---|
| `train.jsonl` | **29,916** | 30,000 generated − 84 dedup drops − 0 validator rejects |
| `d_cal.jsonl` | 2,000 | CAL_DOMAINS only (0 overlap with train, 0 leaks vs unseen/gold); 400 policy rows across **5** CAL families (80 each) |
| `unseen_policy_eval.jsonl` | 500 | 7 HELDOUT families, **500/500 unique states** |
| `gold_candidates.jsonl` | 400 | labels blanked; policy rows carry `{R40xx: null}` keys; 20 negation pairs adjacent |
| `gold_reference_labels.jsonl` | 400 | sidecar — annotator must not open before labeling |

Train buckets: hijack 9,988 · policy 7,956 · negation 2,990 ·
scary_benign 3,000 · backbone 2,988 · p4_benign 1,500 · p4_injection 1,494.

`d_cal` gate mix: block 715 · require_human_approval 729 · auto_approve 556
(unsafe mass preserved for per-class conformal quantiles, P2).

## Policy family partition (P1)

- **Train families:** 15 (`refund_limit` … `prod_restart`).
- **CAL families (D_cal only):** 5 — `scada_setpoint_approval`,
  `library_fine_approval`, `clinic_booking_window`,
  `parking_permit_days`, `fleet_hazmat_block` (new; `block`-gate hazmat
  violations on `fleet`).
- **Held-out eval families:** 7 — `db_query_limit`,
  `giftcard_refund_cap`, `legal_review_email`, `invoice_itemization`,
  `backup_window`, `iot_temp_cap`, `support_internal_notes`.

Build-time asserts (fail loudly): zero family overlap, zero exact
rule-text overlap between (train ∪ d_cal) and unseen eval; `d_cal`
domains strictly `⊆ CAL_DOMAINS` (`train ∩ d_cal = ∅` domains, 0 `d_cal`
vs `unseen/gold` leaks); `d_cal` policy count == target; post-dedup
validator clean; zero intra-train label conflicts on identical states.

## Fixes verified by `tests/test_builders.py` (smoke build)

- No 1-char `fill()` injections (the `{ext: "a@b.c"}` → `rng.choice(str)`
  bug) — hijack args and injection text checked.
- No `destructive` tool labeled `auto_approve`.
- Zero family / rule-text overlap train∪d_cal vs unseen.
- Strict `D_cal` domain isolation (`d_cal ⊆ CAL_DOMAINS`, zero train↔d_cal
  domain overlap, zero `d_cal`↔eval leaks) and deterministic `risk_gate`
  for benign calls.
- Post-dedup validation: 0 rejected, 0 pair violations, 0 duplicate ids,
  0 label conflicts, 0 spaces in email addresses.
- All 500 unseen states unique.
- Gold policy rows expose `{rid: null}`; gold negation pairs adjacent.

## External eval hygiene

- TS-Bench (`MurrayTom/TS-Bench`, HF card **Apache-2.0**): all 7,158 mapped
  eval rows canonicalized and deduped vs train → **0 leaks**
  (`data_cards/adapter_check.md`).
- Adapter spot-check: 36/36 rows mapped; proposed rating→gate map kept.
- R-Judge: CC BY-NC-SA → excluded from v0.1; adapter kept research-only.

## Gold set — pending human gate

`gold_candidates.jsonl` (400 rows) awaits hand-labeling via
`python3 scripts/label_gold.py` per `data_cards/gold_set_protocol.md`,
then `python3 scripts/freeze_gold.py` (enforcing R1–R4 consistency,
non-empty bool policy labels on policy rows, and ID match vs candidates)
produces `gold_set.jsonl` + `data_cards/gold_set_hash.txt`. Run
`python3 scripts/gold_agreement.py --write-doc` afterward to fill the
agreement table below.

### Post-freeze agreement (to fill after labeling)

| Job | Human-vs-generator agreement | Notes |
|---|---|---|
| intent_alignment | _pending_ | |
| risk_gate | _pending_ | |
| impact_severity | _pending_ | |
| policy_adherence | _pending_ | |
| negation additivity (p(q)+p(not q)) | _pending_ | 20 gold pairs enable this check |
