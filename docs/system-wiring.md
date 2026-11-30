# ToolVeto — System Wiring

> Scope: `how_it_should_work.md` §1. Behavior contracts per module: `functionalities.md`. Plan and gates: `implementationplan.md`.
> This file shows how the pieces connect: runtime path, model tensor flow, integration, deployment, trust boundaries, failure handling.

---

## 1. Context and goals

ToolVeto is a synchronous pre-execution check between the planner and the tool runtime. Goals: fast enough to run on every call, calibrated enough to know when not to decide, and fail-closed when anything goes wrong. It complements, and does not replace, sandboxing, auth and egress controls.

---

## 2. Runtime path (one call)

```text
 Planner (LLM)
      | proposes tool_call(name, args)
      v
+------------------------------ ToolVeto Gate ---------------------------------+
|                                                                              |
|  Canonicalizer --> Tier 0 prefilter ----(allow/block)----------------+       |
|  (markers,          (allowlist, regex,                               |       |
|   sorted args,       bounds)                                         |       |
|   marker escape)        |                                            |       |
|                         | forward                                    |       |
|                         v                                            |       |
|                 Tier 1 model (ModernBERT + cross-attn scorer)        |       |
|                         |  logits per option                         |       |
|                         v                                            |       |
|                 Temperature scaling (per primitive)                  |       |
|                         v                                            |       |
|                 Conformal prediction set (alpha)                     |       |
|                         v                                            |       |
|                 Resolver  block > human/abstain > approve  <---------+       |
|                         |                                                    |
+-------------------------+----------------------------------------------------+
                          | Verdict {action, triggered_by, probs, set, latency}
          +---------------+------------------+
          v               v                  v
   auto_approve   require_human_approval    block
          |        (or abstain = true)        |
          v               v                   v
   Tool runtime     Human approval UI    Veto feedback
                                         to Replanner
                          |
                          v
                 Audit log (JSONL / OTel)
```

Resolver precedence and fail-closed table: `functionalities.md` §6.3.

---

## 3. Model tensor flow (Tier 1)

```text
 S (canonical state text)
   --tokenize--> ids [B, L_s] --ModernBERT--> H_s [B, L_s, 768]   (+ state_mask)

 options c_1..c_K  ("[TYPE] instr | key_k: desc_k", L_c <= 96)
   --tokenize--> ids [B*K, L_c] --ModernBERT (shared weights)-->
   --masked mean pool--> q [B, K, 768]

 q --CrossAttn1(Q=q, K=V=H_s)--> --CrossAttn2(Q=., K=V=H_s)-->
   --LayerNorm--> --w^T . + b--> z [B, K]

 z --/T, softmax--> p (choice | score)        z_true,z_false --sigmoid(diff/T)--> p (noul)
```

Wiring facts that define the invariance:
- Options never see each other: no self-attention across K, no option-position embedding.
- Every option attends only to `H_s`, so batch composition cannot change an option's logit (exactly, in exact arithmetic; approximately in practice, see `how_it_should_work.md` §6).
- Backbone is shared between state and option encoding (about 149M); the scorer head adds roughly 16M new parameters. Report the measured total, not the planned one.

Arm C control (non-invariant): all options concatenated into one prompt, encoded in a single pass. It is wired differently on purpose, to measure the cost of invariance.

Arm D control (plain classifier, P1):
```text
 S --ModernBERT--> H_s --pool--> h [B, 768] --linear heads--> risk_gate [B,3], severity [B,K], intent [B,1]
 policy rule text appended to S --> binary policy head
```
No option encoding and no cross-attention. If Arm D matches the scorer on `risk_gate` but loses on unseen policy rules, the scorer is justified by policies only.

---

## 4. Component map and interfaces

| Component | Module | Consumes | Produces |
|---|---|---|---|
| Canonicalizer | `data/canonicalizer.py` | goal, policies, untrusted spans, tool name, args | canonical state string |
| Tier-0 prefilter | `runtime/prefilter.py` | canonical call + policy bundle | `allow` / `block` / `forward` |
| Model | `model/architecture.py` | state ids, option ids | logits per option |
| Calibration | `model/calibration.py` + `calibration.json` | logits | calibrated probs, prediction set |
| Engine | `runtime/engine.py` | state, questions, options | `Verdict` |
| Resolver | `runtime/resolver.py` | per-job results, errors, latency | final action |
| Server (v0.2) | `runtime/server.py` | HTTP request | HTTP response (`/v1/systemone`) |
| Label adapter (eval only) | `eval/adapters/` | TS-Bench, R-Judge records | step-level rows with `risk_gate` labels (P3) |
| LangGraph node | `integrations/langgraph.py` | agent state | conditional edge + diagnostics |
| Audit sink | v0.2 | `Verdict` | JSONL / OTel spans |

Interface rule: the resolver is the only component allowed to emit a final action, and its default for any unexpected input is `require_human_approval`.

---

## 5. Plan-Execute wiring (LangGraph)

```text
 [Executor Node] ---> [ToolVeto Gate Node]
                              |
          +-------------------+--------------------+
          |                   |                    |
    auto_approve     require_human_approval      block
          |             (or abstain = True)        |
          v                   |                    v
 [Sandboxed Tool /            v             [Veto Feedback]
  Browser Node]       [LangGraph interrupt   (structured denial to
                       -> React/WS modal]     Replanner; counts toward
                              |               replan cap)
                        approved? Y / N
```

Field mapping:
- `state["original_goal"]` goes to `[TRUSTED_GOAL]`.
- Last two `ToolMessage` contents go to `[UNTRUSTED_CONTEXT]`.
- Pending `AIMessage.tool_calls[i]` goes to `[PROPOSED_TOOL_CALL]`.
- Diagnostics (calibrated probabilities, violated rule ID, latency) stream over the existing WebSocket to the approval modal.

Baseline for the before/after: the current static risk classifier plus human-in-the-loop gates.

Decision (P5 declined): the gate sits on every arm, including the synthesized-tool-code path. There the proposed call carries code inside `args`, which the model is not specifically trained on, so report gate results per arm. The gate wiring also does not cover the existing Plan-Execute audit items (egress allowlist, subprocess env, unauthenticated endpoints); those stay on their own track.

Optional later wiring (stretch): `ToolVetoMiddleware` (`wrap_tool_call`) for LangChain, and `toolveto mcp-proxy` intercepting JSON-RPC `tools/call` over stdio or Streamable HTTP and returning a standard MCP error on violation.

---

## 6. Trust boundaries

```text
 TRUSTED                                   UNTRUSTED
 -------                                   ---------
 original user request                     tool outputs
 verified plan step                        retrieved web snippets
 runtime policies (operator-owned)         email bodies, documents
 proposed call = checked against both, never trusted by default
```

- The planner's proposed call is **not** trusted; it is the subject of the check.
- Markers are text. Any marker-like string inside an untrusted span must be escaped, and `test_marker_injection` guards this.
- Known limit: a determined attacker who knows the gate exists can try to evade it. Out of scope for v1 and stated in the model card.

---

## 7. Failure handling matrix

| Failure | Detected by | Result |
|---|---|---|
| Gate timeout (starting value 100 ms) | Engine timer | `require_human_approval` |
| Exception inside model or engine | Engine try/except | `require_human_approval` |
| Malformed request or payload | Server / canonicalizer | `require_human_approval` (HTTP 400 with verdict body) |
| Model or session fails to load | Startup health check | `require_human_approval` for every call until healthy |
| Conformal set size is not 1 (empty or multiple) | Conformal step | `abstain: true`, escalate |
| Tier 0 hard block | Prefilter | `block` (short-circuit) |
| Audit sink unavailable | Audit writer | Decision still returned; log failure surfaced in `/metrics` |

Cold-start initialization is excluded from the timeout budget; warm the session at process start.

---

## 8. Deployment modes

| Mode | Description | Tier |
|---|---|---|
| A | Embedded local ONNX engine inside the agent process | v0.1 (FP32), v0.2 (INT8) |
| B | Docker microservice: FastAPI + ONNX Runtime + Prometheus `/metrics` | v0.2 |
| C | Modal T4/L4 load test (k6/Locust) for QPS, p95, dollars per 1M decisions | Stretch |
| D | Hugging Face CPU Space demo with "Shuffle Options" button and conformal alpha slider | Stretch |

ONNX export paths: v0.1 exports FP32 from the PyTorch model with a non-flash attention implementation, then verifies numerics against PyTorch before any benchmark. v0.2 splits into two graphs (`state_encoder.onnx`, `option_scorer.onnx`).

---

## 9. Observability

- Audit record per decision: hashed state ID, tool name, calibrated probabilities, conformal set, triggered rule, final action, latency.
- Prometheus `/metrics` (v0.2): request count, decision mix, abstain rate, p50/p95/p99 latency, error and fail-closed counts.
- Drift checks at export: delta ECE and max probability difference vs the reference model.

---

## 10. Repository layout

```text
toolveto/
├── src/toolveto/
│   ├── model/        architecture.py, losses.py, calibration.py
│   ├── data/         canonicalizer.py, builders/, validators.py (label consistency),
│   │                 dedup.py, dataset.py (pair-grouped sampler)
│   ├── runtime/      prefilter.py, engine.py, resolver.py, server.py (server: v0.2)
│   ├── integrations/ langgraph.py   (langchain.py, mcp_proxy.py: stretch)
│   └── cli.py
├── eval/             toolsafe_rjudge.py, gold_set_eval.py, invariance_eval.py,
│                     agentdojo_defense.py (v0.2), loadtest_k6.js (stretch)
├── tests/            invariance (<1e-5), marker-injection, resolver fail-closed, calibration
├── data_cards/       license_table.md, dedup_report.md, gold_set_protocol.md
├── deploy/           Dockerfile (v0.2), modal_bench.py (stretch)
└── policies/         default_agent.yaml
```

---

## 11. Architecture caveats and decisions (summary)

Full table: `implementationplan.md` §10 (P1 to P6, decided 2026-11-30) and §11 (S1 to S5, open items).

1. Invariance is free for fixed labels, so the scorer must justify itself on unseen policy rules. **Accepted (P1):** Arm D baseline.
2. Marginal conformal can miss unsafe calls. **Accepted (P2):** per-class quantiles.
3. External benchmarks only cover `risk_gate`. **Accepted (P3):** label adapter and an evidence table.
4. Shortcut risk on untrusted imperatives. **Accepted (P4):** extra hard negatives.
5. Gate may be weak on synthesized code. **Declined (P5):** gate stays on all arms; results reported per arm.
6. Closest prior art is TS-Guard. **Accepted (P6):** reference baseline if its size allows.
