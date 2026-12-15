# llm-tool-router

**A domain-agnostic, asymmetric-safe dual-lane tool-eligibility router for LLM, MCP, and voice agents.**

[English](README.md) | [简体中文](README_zh.md) | [Architecture & Systems Thinking](docs/ARCHITECTURE.md) | [Known Limitations & Roadmap](docs/LIMITATIONS_AND_ROADMAP.md)

[![CI](https://github.com/vuco19725-jpg/llm-tool-router/actions/workflows/ci.yml/badge.svg)](https://github.com/vuco19725-jpg/llm-tool-router/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Core Dependencies](https://img.shields.io/badge/core%20deps-0-brightgreen.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why `llm-tool-router`?

### 1. Concrete Complexity Reduction (What Changes in Production)

Attaching dozens of OpenAI / MCP tool schemas to a frontier LLM on every user turn forces **every conversational, educational, or negated utterance** through the heaviest possible inference path. `llm-tool-router` collapses that runtime complexity into deterministic, sub-millisecond local tiers:

| Dimension | Traditional All-Cloud / LLM-Router Path | With `llm-tool-router` (Dual-Lane Eligibility Gate) |
|---|---|---|
| **Routing Decision Complexity** | Serial LLM forward pass (`500–1,200ms`, GPU/API-bound, probabilistic) | **Pure local lexical gates (`~0.01–0.5ms` CPU, 0 network)** + optional single-pass frozen Int8 ONNX (`~15ms` CPU) |
| **Non-Tool Turn Execution** | Full tool-schema prompt prefill + frontier cloud reasoning (`1.5–4s`, `10x–60x` token cost) | **Zero-schema Fast local/small LLM direct reply (`~200–400ms`)** |
| **Elliptical Multi-Turn Follow-Up** | Re-enter Cloud Planner & risk re-invoking tools (`2–4s`) | **Bounded Execution Frame hint on Fast lane (`~200ms`)** |
| **Negation / Knowledge Safety** | Pure vector routers confuse *"don't restart"* with *"restart"*; LLMs still misfire tools | **Deterministic one-vote suppression + clause-scoped recovery** |
| **Fixing a Production Misroute** | Retrain model or tweak global prompts (days, non-monotonic, risks breaking other turns) | **Add 1 declarative rule + 1 JSONL regression case (minutes, deterministic, monotonic)** |

### 2. Where It Fits (and Where It Doesn't)

**High-ROI Application Scenarios** (interactive systems where 60%–85%+ of turns do not need tools, and latency/safety are critical):
- **Real-Time Voice Agents & Smart Hardware**: Strict sub-second response budgets where casual chat must bypass cloud tool planning, while real commands (*weather, media, device control*) must never be silently dropped.
- **Tool-Rich MCP Hosts & Enterprise Copilots (DevOps / SQL / BI / CRM)**: Agents exposing 10–100+ tools where sending full schemas on every turn inflates prompt prefill latency and creates risk of destructive misfires on negated or hypothetical queries (*"don't restart prod"*, *"what if we drop..."*).
- **Customer Support & Hybrid Knowledge Assistants**: Separating routine FAQ / conversational turns (Fast lane) from transactional actions like order lookup, ticketing, or refunds (Planner lane).

**When You Do NOT Need This**: Offline batch pipelines or single-purpose workflows where every request unconditionally invokes a tool and 2–4s latency is acceptable.

### 3. Comparison With Existing Approaches

| Approach | Core Limitation in Tool-Calling Agents |
|---|---|
| **Always-On Cloud Tool LLM** | Casual turns pay full tool-schema prompt overhead, high tail latency, and API cost. |
| **Small LLM Pre-Router** | Adds an extra serial LLM hop before generation starts and still exhibits non-deterministic drops. |
| **Pure Embedding Router (`semantic-router`, etc.)** | Symmetric classification; embeddings struggle to separate negation, hypotheticals, and knowledge questions from real imperatives. |
| **`llm-tool-router`** | **Domain-agnostic & tool-agnostic.** Decides only *tool eligibility* (`PLANNER` vs `FAST`), degrades asymmetrically toward `PLANNER` when uncertain, and backs statistical layers with deterministic rules. |

---

## Core Engineering Philosophy: Rule-Backed Fallback Is a Feature, Not Technical Debt

Many AI teams hesitate to write deterministic rules out of "model purism," trying to solve every edge case purely through prompts or fine-tuning. In production routing, that trade-off is upside down:

- **Principle**: *Prefer patching edge cases with deterministic rules over letting real user experiences fail silently.*
- **The Cost Reality**: Even scaling to thousands or tens of thousands of compiled lexical signals/rules costs **sub-millisecond CPU time and negligible RAM** — effectively zero server overhead — while eliminating real-world failure modes with 100% determinism.
- **Universal Production Pattern**: Models handle open-set generalization; **deterministic rules provide the guaranteed floor**; every production misroute is fed back into the offline JSONL replay suite so fixed bugs never regress. `llm-tool-router` exists to make this continuous rule-backed fallback **structured, observable (`reason_codes`), and maintainable** instead of ad-hoc `if/else` spaghetti.

---

## Architecture Overview

```mermaid
flowchart TD
    U[User Utterance] --> R[ToolEligibilityRouter<br/>Local, Zero Network Calls, Any Tool Domain]
    R --> G1[1. Declarative Signals & Rules<br/>User-Defined Domains, <0.5ms]
    G1 --> G2[2. Sequential GateChain<br/>Negation / Hypothetical / Knowledge<br/>+ Clause-Scoped Recovery + Capability Gate]
    G2 --> G3{Eligible Rules<br/>Survive?}
    G3 -- Yes --> P[PLANNER Lane<br/>Cloud LLM + Any OpenAI / MCP Tools]
    G3 -- No --> F1{Active Execution Frame<br/>+ Ellipsis Follow-up?}
    F1 -- Yes --> FAST_HINT[FAST Lane + 1-line Frame Hint<br/>Follow-up answered directly in ~200ms]
    F1 -- No --> OS{Open-Set Language<br/>Unmatched by Lexical Rules?}
    OS -- No --> FAST[FAST Lane<br/>Local Small LLM Direct Reply]
    OS -- Yes --> SEM[3. Optional Pluggable Semantic Layer<br/>Closed-Class Lexical -> Single-Pass Encoder<br/>+ Negative-Bank 3-Gate + Linear Non-Request Head]
    SEM -- Confident Non-Request --> FAST
    SEM -- Domain Hit / Uncertain / Degraded --> P
    P --> AB{Planner Emits<br/>tool_calls?}
    AB -- No / Abstain --> FAST
    AB -- Yes --> EXEC[Execute Tools & Record Frame] --> SUM[FAST Lane Summary<br/>Persona + Grounded Facts]
```

---

## Installation

```bash
# Pure-Python core (zero external dependencies, <1ms lexical routing)
pip install -e .

# With optional local ONNX Int8 semantic probe & linear gate
pip install -e ".[semantic]"
```

---

## Quickstart: Plug Into Any Tool Domain

Define your own categories, signals, rules, and suppression gates in minutes — whether you are building a **DevOps copilot**, **SQL/BI assistant**, **CRM bot**, or **MCP agent**:

```python
from llm_tool_router import RouterBuilder, SignalKind

router = (
    RouterBuilder()
    .add_signal("sql_query", r"(统计.*订单|query.*db|select\s+)")
    .add_signal("service_restart", r"(重启.*服务|restart.*service)")
    .add_signal(
        "negated_action",
        r"(别|不要|千万别|don'?t|never).{0,10}(重启|restart)",
        kind=SignalKind.SUPPRESSION,
    )
    .add_signal("knowledge_question", r"(原理|how does|explain)", kind=SignalKind.SUPPRESSION)
    .add_rule("sql-v1", category="database", require_all=["sql_query"])
    .add_rule("ops-restart-v1", category="ops_action", require_all=["service_restart"])
    .build()
)

print(router.route("帮我统计一下昨天的失败订单数").target_lane)       # -> "planner"
print(router.route("千万别重启生产服务").target_lane)                 # -> "fast"
print(router.route("帮我统计昨天失败订单，先别重启服务").categories)   # -> frozenset({'database'})
```

Run the standalone custom-domain example:

```bash
python examples/custom_domain_devops.py
```

### Three Built-In Extension Points

| Extension Point | How You Plug In |
|---|---|
| **Custom Domains & Gates** | `RouterBuilder` (`add_signal`, `add_rule`, `add_category_veto`, `add_knowledge_exemption`) |
| **Any OpenAI / MCP Tools** | `derive_available_categories(tool_schemas, tool_to_category)` + `DualLaneOrchestrator` (see [openai_compatible_example.py](examples/openai_compatible_example.py)) |
| **Any Embedding Model** | Implement `TextEncoder.encode(texts) -> list[list[float]]` or use built-in `ONNXTextEncoder` (e.g., quantized `all-MiniLM-L6-v2` ONNX + `tokenizer.json`) |

### Optional Semantic Layer & Custom Offline Evaluation

```python
from llm_tool_router import LinearNonRequestHead, ONNXTextEncoder, SemanticLayer

encoder = ONNXTextEncoder("./models/all-MiniLM-L6-v2-onnx")  # model_quantized.onnx + tokenizer.json
semantic = SemanticLayer(
    encoder=encoder,
    domain_anchors={"sql_query": ["query database", "count yesterday orders"]},
    domain_to_category={"sql_query": "database"},
    negative_corpus=["how are you doing today", "tell me a joke"],
    linear_head=LinearNonRequestHead(weights=(...), bias=0.0, threshold=0.77),
)
# Attach via RouterBuilder().with_semantic_layer(semantic)
```

Evaluate your own custom router against your own JSONL production logs:

```bash
llm-tool-router-eval my_logs.jsonl --router examples.custom_domain_devops:build_ops_router
```

---

## Reference Example & Benchmark (Voice Assistant Domain)

To demonstrate end-to-end effectiveness on a concrete, latency-sensitive toolset (weather, media, search, device control), the repo ships a **reference bilingual preset** (`build_bilingual_assistant_router()`), a zero-API-key **Dual-Lane Orchestrator Demo**, and an offline **JSONL Evaluation Suite**:

> **Note:** Weather / media / camera / search are **illustrative reference tools only** — the router architecture itself is completely domain-agnostic.

```bash
python examples/dual_lane_demo.py
python benchmarks/run_benchmark.py
```

Verified output of `benchmarks/run_benchmark.py`:

```text
=== llm-tool-router Offline Evaluation ===
Total cases            : 35 (core=32, known_limitations=3)
Core accuracy          : 32/32 (100.0%)
Tool recall (Zero-FN)  : 13/13 (100.0%)
Non-tool kept on Fast  : 19/19 (100.0%)
Negation/Suppress acc  : 11/11 (100.0%)
Known limitations gap  : 3/3 explicitly reproduced
Routing latency        : p50=0.011ms, p95=0.025ms
```

---

## Known Limitations (Transparent by Design)

Rather than claiming "99% accuracy everywhere," we explicitly document where the current v0.1 architecture falls short and track those exact cases in `benchmarks/bilingual_suite.jsonl` (`"known_limitation": true`):

### Chinese Path Limitations (Deterministic Lexical Ceiling)
- **Zero lexical generalization**: Implicit tool intents without explicit trigger words (e.g., comparing two cities' temperatures without mentioning `"天气"` / `"温度"`) miss lexical rules and fall to `ABSTAIN` (Fast lane).
- **Unpunctuated ASR clauses**: Clause-scoped recovery currently splits on punctuation (`[，。！？；,.!?;]`). Long, unpunctuated ASR transcripts containing a trailing negation can still be suppressed as a whole.
- **No Chinese lightweight semantic second-catch yet**: Planned in Roadmap (`zh_semantic_gate`).

### English / Open-Set Path Limitations (Frozen Encoder + Linear Head Ceiling)
- **Open-tail chitchat tax without semantic head**: Without an attached semantic/linear gate, long-tail open-set chitchat not matched by closed-class lexical filters safely falls back to `PLANNER` (paying one extra planner hop before abstention fallback).
- **Capability Miss on frozen encoders**: Frozen sentence embeddings struggle to distinguish same-verb, out-of-capability object requests (e.g., *"find a board game"* vs *"find an album"*).
- **Polite indirect requests**: Linear non-request classifiers can mislearn overly polite phrasing (*"Would you mind checking..."*) as non-requests unless balanced in training data.

See **[docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md)** for full details and open contribution targets!

---

## License

MIT License — see [LICENSE](LICENSE).
