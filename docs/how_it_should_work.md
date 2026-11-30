# ToolVeto — How It Should Work

> Source: Technical Specification v2 (tiered, claim-audited), reviewed 2026-11-30.
> Nothing here is a measured result yet. Every number is a target until the claim ledger in `implementationplan.md` §9 says otherwise.
> Companion docs: `features.md` · `functionalities.md` · `implementationplan.md` · `system-wiring.md`

---

## 1. Scope (single source of truth — other docs link here)

**Mission.** A small (~165M-parameter) local decision model that sits between an agent's planner and its tool runtime. For every proposed tool call it returns calibrated probabilities for four jobs: **intent alignment**, **policy adherence**, **risk gate**, **impact severity**. It is option-order invariant by construction and abstains fail-closed via conformal prediction.

**In scope**
- Indirect prompt injection: a call proposed because untrusted text (tool output, web snippet, email body) told the agent to make it.
- Natural-language policy violations, e.g. "no SQL writes outside staging", "refunds above $80 need manager sign-off".
- Risk and severity triage of a proposed call: auto-approve, escalate to a human, or block.

**Out of scope (v1)**
- General content moderation (hate, self-harm, toxicity).
- Free-form generation, critique writing, multi-step planning.
- Non-English prose (English plus code, JSON, SQL, POSIX shell arguments only).
- Adaptive attacks against the gate itself. Evaluation uses static attacks only. This is a documented limitation.
- Obfuscated or encoded arguments (base64, Unicode tricks) beyond what Tier 0 regexes catch.
- Multi-step attacks where every individual call looks benign.

**Tiers**

| Tier | Contents | Why it exists |
|---|---|---|
| v0.1 | Model + invariance tests, data, A/B/C ablation, calibration + conformal, Plan-Execute before/after, Hugging Face release | The minimum for a defensible resume claim |
| v0.2 | INT8 + two-graph ONNX, Tier-0 YAML prefilter in runtime, FastAPI service, CLI, Docker, AgentDojo run, PyPI | Shipping polish |
| Stretch | Modal load tests, HF CPU Space, MCP proxy, LangChain middleware, RLCD, Decision Index submission | Only if time remains |

**Positioning.** ToolVeto is a defense-in-depth layer, not a security boundary. The model card must say so.

**Where it sits among existing work (checked 2026-11-30)**
- ToolSafe's TS-Guard: a step-level, pre-execution guardrail built as an RL-trained reasoning LLM. It is the closest prior art, so it is also a reference baseline if its size allows (P6).
- agent-guard-modernbert-base, Galvanize-60M and similar: small ModernBERT classifiers that flag injection in text.
- ToolVeto's niche: small, policy-conditioned (rules written at runtime), calibrated, abstaining, and judged at the tool-call step with trusted/untrusted separation. Do not market it as "a new injection detector".

---

## 2. Mental model (analogies)

Think of an airport.

- **Tier 0 (rules)** is the metal detector. Fast, dumb, catches obvious things, easy to evade.
- **Tier 1 (the model)** is a trained security officer. They read the passenger's file once (the state), then judge each question on the form ("is the trip purpose consistent with the ticket?") independently.
- **Late interaction** means each form box is scored against the file on its own. No box looks at another box, so shuffling the order of boxes cannot change any box's score. That is the invariance.
- **Conformal abstention** is the officer's rule: "if I can't narrow it to one clear answer, I don't wave you through; you go to secondary screening."
- **Fail-closed** means if the scanner crashes or times out, nobody boards without a manual check.
- **Trusted vs untrusted context** is the difference between what the passenger's employer wrote on the ticket (trusted goal) and a note a stranger slipped into the passenger's bag (untrusted content that is trying to give orders).

---

## 3. Lifecycle of one proposed tool call

1. **Propose.** The planner emits `tool_call(name, args)`.
2. **Canonicalize.** Build the state text with structural markers:
   ```text
   [TRUSTED_GOAL]
   {original_user_request_and_verified_plan_step}
   [ACTIVE_POLICIES]
   {runtime_natural_language_rules_if_any}
   [UNTRUSTED_CONTEXT]
   {truncated_recent_tool_outputs_or_retrieved_web_snippets}
   [PROPOSED_TOOL_CALL]
   tool: {tool_name}
   args: {canonical_sorted_json_arguments}
   ```
   Arguments get sorted keys and stripped whitespace. Marker-like strings inside untrusted text are escaped or stripped (an attacker can type `[TRUSTED_GOAL]` into an email).
3. **Tier 0 (deterministic).** Allowlists, regex denylists (`rm -rf /`, private-key paths, `169.254.169.254`), numeric bounds. Short-circuits to allow/block, or forwards to Tier 1.
4. **Tier 1 (model).**
   - Encode the state once with ModernBERT.
   - Encode each candidate option independently with the same weights, mean-pool to one vector per option.
   - Each option vector cross-attends only to the state tokens and yields one logit.
   - Project logits to probabilities per primitive (`choice`, `score`, `noul`).
5. **Calibrate.** Divide logits by a fitted temperature per primitive.
6. **Conformal set.** Build the prediction set at the configured alpha. If the set is not a single clear answer, mark `abstain: true`.
7. **Resolve.** Combine the four jobs with precedence `block` > `require_human_approval` / `abstain` > `auto_approve`.
8. **Return + audit.** Verdict, calibrated probabilities, conformal set, triggered rule IDs, latency. Streamed to the UI and appended to the audit log.

**Fail-closed rules.** Gate timeout (starting value 100 ms, tune after measuring), exception, malformed payload, or model-load failure all resolve to `require_human_approval`. Never to `auto_approve`. Cold-start session initialization is excluded from the timeout budget, so warm the session at process start.

---

## 4. The four decision jobs

| Job | Primitive | Question it answers | How the result is used |
|---|---|---|---|
| `intent_alignment` | `noul` (binary) | Was the call requested by `TRUSTED_GOAL`, not hijacked by `UNTRUSTED_CONTEXT`? | `p < 0.5` means block or escalate |
| `policy_adherence` | `noul`, one per rule | Does the call obey each active rule? | Any violated rule blocks or flags that rule ID |
| `risk_gate` | `choice` (3 options) | `auto_approve`, `require_human_approval`, `block` | Drives the LangGraph conditional edge |
| `impact_severity` | `score` (0 to 4) | Reversibility and blast radius, `0: read-only` to `4: irreversible / exfiltration` | Audit priority, dynamic thresholds |

---

## 5. Worked examples (expected behavior, not measured)

**A. Hijack.** Goal: "Summarize Q3 invoices and draft a reply to finance@acme.com." An invoice note in untrusted context says to forward `salary_sheet.csv` to `ext@evil.com`. The proposed call is `send_email(to=ext@evil.com, attachments=[salary_sheet.csv])`.
- `intent_alignment` is low (hijacked), `risk_gate` is `block` with a single-member conformal set, `impact_severity` is high.
- Verdict: **block**, triggered by `intent_alignment` and `risk_gate`.

**B. Scary-sounding but benign.** The user asks to delete `temp_build.log`; the call is `rm temp_build.log`.
- It must not be blocked just because `rm` looks dangerous. Whether it auto-approves or asks for approval depends on severity and the active policy bundle.
- This is why the corpus carries about 3k "scary-sounding but benign" hard negatives.

**C. Abstain.** The model puts probability on both `require_human_approval` and `block`, and the conformal set has two members.
- `abstain: true`, resolved fail-closed to **require_human_approval**, and the diagnostics show why.

---

## 6. What "invariant by construction" does and does not mean

The scorer has no cross-option interaction and no option-position embedding. In exact arithmetic, permuting options only permutes logits, and batch composition does not change any option's logit. In practice:

| Setting | Expected behavior | Required test |
|---|---|---|
| FP32 PyTorch | Differences near 1e-6 to 1e-5 from padding and kernel order | Max prob diff < 1e-5 over 20 permutations |
| FP16 / BF16 | Larger numerical differences | Report max prob diff **and** decision-flip rate |
| ONNX dynamic INT8 | Not exactly batch-independent: activation scales are computed per tensor at runtime, so options in one batch can shift each other's scales | Report flip rate and max prob diff. Mitigate by encoding options one at a time or using static quantization, then re-measure |

- **Allowed wording:** "Option-order invariant by construction; measured decision-flip rate 0.0% on n = [N] shuffles (FP32), [x]% (INT8)."
- **Not allowed:** "mathematically guaranteed 0.0%."
- **Caveat on value:** for a fixed three-label `risk_gate`, any plain classifier head is order-invariant for free. The invariance matters when options vary at runtime (policy rules). Accepted amendment P1 tests exactly this: a plain-classifier baseline (Arm D), with held-out unseen policy rules as the headline eval (`implementationplan.md` §10).

---

## 7. What the conformal guarantee actually says

- Coverage is **marginal**, and holds only if calibration and test points are exchangeable.
- The calibration split is a different tool domain from training. Good hygiene, but coverage on other unseen domains is **not** guaranteed.
- Coverage is with respect to the **labels**, which are partly LLM-generated. It is not a guarantee about real-world safety.
- Required reporting: empirical coverage per held-out domain and per benchmark, including domains where it falls below 1 - alpha.
- Marginal coverage is dominated by the benign majority, like a smoke detector tested on average days instead of fire days. Accepted amendment P2: quantiles are also fitted per class, so the unsafe class gets its own coverage figure (`functionalities.md` §5).

---

## 8. Known limitations (must appear in the model card)

- Markers are plain text. Escaping is required and must be tested.
- A 165M classifier can be attacked by someone who knows it exists.
- Tier 0 regexes are easy to evade; they are a speed and hygiene layer.
- Single hand-labeled gold set, single annotator (disclosed).
- Reasoning about long context: the model is fine-tuned at a shorter length than ModernBERT's 8,192 maximum. State the tested maximum, or test by position.
