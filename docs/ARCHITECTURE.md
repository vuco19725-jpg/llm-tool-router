# Architecture & Systems Thinking

This document explains **why** `llm-tool-router` is designed the way it is — including the multi-layer responsibility cascade, the hypotheses we empirically falsified, how tool assembly & multi-turn context interact with routing, and how production failures feed back into permanent regressions.

---

## 1. The Core Problem & Asymmetric Cost Axiom

In real-time voice assistants and production MCP agents, every turn faces an asymmetric trade-off between two execution lanes:

- **Fast Lane** (local small LLM, e.g., 7B–9B, or cheap fast API): ~200–400ms first token, minimal cost, **no tool schemas attached**.
- **Planner Lane** (frontier cloud LLM + full OpenAI/MCP tool schemas): 1.5–4s latency, 10x–60x token/API cost, **full tool planning**.

The two routing error directions are **NOT symmetric**:

| Misroute Direction | Consequence | Recoverable? |
|---|---|---|
| Casual chat sent to `PLANNER` | Extra 1–3s wait | **Yes** — Planner emits reachable abstention and silently falls back to `FAST`. |
| Tool request dropped to `FAST` | **Capability vanishes for that turn**; small LLM often hallucinates *"Done!"* | **No** — silent functional failure. |

**Axiom #1 (Directional Fail-Safe):** Every uncertain, degraded, or unmapped path must fail toward `PLANNER` (slower but safe), never silently drop into `FAST`.

---

## 2. Why We Rejected 4 Mainstream Alternatives

| Rejected Approach | Why It Failed in Practice |
|---|---|
| **1. Always-On Tool Cloud LLM** | 80%+ of conversational turns don't need tools, yet every turn pays full tool-schema prompt prefill, latency, and cost. |
| **2. Pre-Routing with a Small LLM** | Adds a mandatory serial LLM hop (~0.5–1.2s) before generation starts, and still suffers from non-deterministic tool drops. |
| **3. Pure Embedding / Dual-Threshold Vector Routing** | Embeddings cannot reliably separate **negation** (*"don't restart service"* vs *"restart service"*), **hypotheticals** (*"what if I..."*), or **knowledge questions** (*"how does X work?"*). Naive dual-threshold vector gating drops a large fraction of valid tool requests. |
| **4. Fine-Tuning the Encoder Body (e.g., SetFit on Synthetic Data)** | Fine-tuning small encoders on synthetic/small domain corpora easily overfits surface phrasing and degrades out-of-distribution generalization. Keeping the encoder **frozen** and stacking a **negative-corpus density 3-gate + lightweight linear head** is far more transparent, debuggable, and stable. |

---

## 3. The 4-Layer Responsibility Cascade

Instead of asking one classifier to solve everything, `llm-tool-router` assigns each layer only what it is structurally reliable at:

```
Layer 0: Safety / Exit Short-Circuit (App Layer)
   └─ Deterministic wordlists for session exit / safety stops (never probabilistic)

Layer 1: Constructive Lexical Signals -> Rules -> Sequential GateChain (<0.5ms)
   ├─ Multi-intent rule evaluation (never truncates to top-1)
   ├─ Gate 1: Non-executable suppression (negation / hypothetical / past-tense)
   │          + Clause-Scoped Recovery (rescues valid positive clauses in mixed sentences)
   ├─ Gate 2: Explicit category vetoes (e.g. "don't search online" strips only web_search)
   ├─ Gate 3: Capability Gate (derived from active OpenAI/MCP tool schemas; STRICT or FAIL_OPEN)
   └─ Gate 4: Knowledge / Capability question suppression (with explicit exemptions)

Layer 2: Multi-Turn Context & Execution Frames (Zero-Latency Follow-Up)
   ├─ Bounded monotonic-TTL `ToolFrameStore` (ring buffer + active pruning + event invalidation)
   ├─ Context-dependent rules (e.g. "louder", "play again") require matching recent frame/tool
   └─ Ellipsis Follow-Up Rescue ("What about tomorrow?"):
      Stays on FAST lane with a 1-line `frame_hint` (~200ms) instead of a 4s Planner round-trip!

Layer 3: Open-Set Fallback Cascade (Optional `[semantic]` Plugin)
   ├─ Closed-class lexical filter (exact chitchat + negation/knowledge suppression)
   ├─ Single-Pass Frozen Encoder (`ONNXTextEncoder` with CPU arena & mem_pattern disabled)
   │    ├─ Domain Anchor Probe + Top-M Negative-Corpus Density 3-Gate (conf, margin, conf - neg)
   │    └─ Binary Logistic Non-Request Head (0ms extra ONNX inference via shared vector!)
   └─ Degraded / Uncertain -> PLANNER (directional fail-safe)

Layer 4: Dual-Lane Execution, Tool Snapshot Invariance & Reachable Abstention
   ├─ Unified tool assembly across in-process plugins, local MCP, device MCP, and remote MCP
   ├─ Per-turn immutable tool snapshot (mid-turn tool discovery never mutates an in-flight loop)
   ├─ Reachable Abstention: Planner prose NEVER speaks to the user; if no tool is called or the
   │  explicit abstention token is emitted, orchestrator silently falls back to FAST lane
   └─ Fast Summary Wave: Grounded tool results are summarized by FAST lane in consistent persona
```

---

## 4. Deep Architectural Decisions Worth Highlighting

### A. Constructive vs. Statistical Evidence Separation
Changing execution lanes (removing the Planner safety net) should rely primarily on **constructive evidence** (deterministic signals/vetoes/closed-class rules) or a strictly calibrated high-precision non-request head. Statistical domain similarity is used to **enrich** routing metadata and hints without silently dropping requests.

### B. Why Execution Frame Ellipsis Rescue Goes to `FAST`, Not `PLANNER`
An intuitive first design sends elliptical follow-ups (*"What about tomorrow?"*) back to `PLANNER`. In practice, when the previous tool call already returned multi-day or rich structured facts in conversation context, re-entering `PLANNER` pays ~2–4s latency and triggers prose suppression only to answer a factual follow-up. Injecting a concise 1-line `frame_hint` into the `FAST` lane resolves content follow-ups in ~200ms while preserving context-aware rules for true action follow-ups (*"play it again"*, *"louder"*).

### C. Why Reachable Abstention Must Be Explicit
Empirical testing across frontier and mid-sized LLMs shows that instructing a model to *"output an empty response if no tool is needed"* is virtually unreachable (models almost always emit conversational text or hallucinate a harmless tool call). Providing an explicit, concrete abstention exit (e.g., `NO_TOOL_NEEDED` / `无需工具`) gives the Planner a reliable escape hatch back to `FAST`.

### D. Production Memory Lesson in `ONNXTextEncoder`
Under variable-length real-time utterances, ONNX Runtime's default CPU memory arena (`enable_cpu_mem_arena=True`) and memory pattern planner (`enable_mem_pattern=True`) repeatedly re-plan allocations and can cause geometric RSS memory growth in long-running Python services. Disabling both flags lets the system allocator reclaim buffers predictably.

### E. Rule-Backed Fallback & Accident-Driven Regression ("Prefer Rules Over Silent UX Failures")
A production router is never "finished on day one." Unlike model fine-tuning or global prompt tweaks — which are slow, probabilistic, and frequently cause non-monotonic regressions — **deterministic lexical rules are virtually free at runtime** (even scaling to thousands or tens of thousands of compiled rules costs sub-millisecond CPU time and negligible RAM).

Therefore, `llm-tool-router` embraces a universal production routing rule: **models provide open-set generalization, while deterministic rules provide the guaranteed floor.** Whenever a real production misroute occurs (e.g., *"What about tomorrow?"* hallucinating facts, *"Louder"* claiming completion without execution, or a mixed clause being over-suppressed), you immediately patch the boundary with a declarative rule/veto and freeze the incident sentence into the JSONL replay suite (`llm-tool-router-eval`). Every incident permanently raises the system's reliability floor without degrading into unmaintainable `if/else` spaghetti.
