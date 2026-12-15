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

### 3. Comparison With Real Open-Source LLM & MCP Routers

Rather than competing as another heavy API proxy or model-quality gateway, `llm-tool-router` solves the **application-level tool-eligibility, safety gating, and multi-turn follow-up layer** that existing routers leave open:

| Open-Source Project | Primary Focus | Negation / Hypothetical / Knowledge Gates + Clause Recovery | Multi-Turn Execution Frame Rescue | Asymmetric Safety (Zero-FN Priority) | Monotonic Rule-Backed Patching | Core Deps |
|---|---|---|---|---|---|---|
| [`lm-sys/RouteLLM`](https://github.com/lm-sys/RouteLLM) | Strong vs. weak LLM quality/cost routing | No | No | No (symmetric quality) | No | Heavy (classifiers/proxy) |
| [`aurelio-labs/semantic-router`](https://github.com/aurelio-labs/semantic-router) | Vector embedding intent/tool routing | No (embeddings confuse negation) | No | No (symmetric) | Limited | Embedding model |
| [`vllm-project/semantic-router`](https://github.com/vllm-project/semantic-router) | Rust/vLLM serving cluster gateway | No | No | Partial (SLO routing) | No | Heavy (Rust / vLLM) |
| `Mcp-Dynamic-Router` | BM25 / vector Top-K MCP tool retrieval | No (BM25 cannot judge negation) | No | No | Limited | Sidecar service |
| **`llm-tool-router`** | **Dual-lane tool-eligibility gate** | **Yes (deterministic + clause recovery)** | **Yes (bounded TTL frames)** | **Yes (fail-safe to Planner + abstention)** | **Yes (declarative + JSONL replay)** | **0 (pure Python)** |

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

## Quickstart: 30-Second Zero-Regex Cold Start or Custom Rules

### Option A: Zero-Regex Cold Start Directly From Your OpenAI / MCP `tools`

Plug in any existing OpenAI or MCP `tools` list immediately via built-in zero-dependency BM25 + default negation/knowledge suppression gates, and optionally prune the Planner's tool list with `prune_tools_by_decision()`:

```python
from llm_tool_router import RouterBuilder, prune_tools_by_decision

router = RouterBuilder.from_tools(my_openai_or_mcp_tools, tool_to_category=tool_map).build()
decision = router.route("Don't restart the production service")   # -> target_lane == "fast"
decision2 = router.route("Query yesterday's failed orders")       # -> target_lane == "planner"
narrow_tools = prune_tools_by_decision(my_openai_or_mcp_tools, decision2, tool_map)
```

### Option B: Declarative Custom Rules (Full Precision & Clause-Scoped Recovery)

Define your own categories, signals, rules, and suppression gates — or chain `.add_signal()` / `.add_rule()` right onto `RouterBuilder.from_tools(...)` whenever production reveals an edge case:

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

## Benchmarks: Adversarial Regression vs. Untouched Public Dataset Blind Eval

We intentionally separate **two distinct evaluations** so readers never confuse deterministic gate verification with out-of-distribution generalization:

### Table 1: Deterministic & Adversarial Regression Suite (108 curated cases)

Verifies gate logic (negation, hypotheticals, knowledge questions, clause-scoped recovery, and execution frames) on `benchmarks/bilingual_suite.jsonl` (100 core + 8 tagged known limitations; **not** an official external leaderboard score). Run `python benchmarks/compare_baselines.py`:

| System | Tool Recall (Zero-FN) | Non-Tool Kept Fast | Negation / Knowledge Acc | Clause Recovery | Frame Rescue | Latency p50 |
|---|---|---|---|---|---|---|
| Always-On Cloud Planner | 39/39 (100.0%) | 0/61 (0.0%) | 0/30 (0.0%) | 4/4 (100.0%) | 0/6 (0.0%) | 0.000ms |
| Pure BM25 Baseline (No Gates) | 39/39 (100.0%) | 22/61 (36.1%) | **0/30 (0.0%)** | 4/4 (100.0%) | 4/6 (66.7%) | 0.008ms |
| `llm-tool-router` (Zero-Regex `from_tools`) | **38/39 (97.4%)** | **47/61 (77.0%)** | **25/30 (83.3%)** | **4/4 (100.0%)** | 4/6 (66.7%) | 0.031ms |
| **`llm-tool-router` (Rules + Gates + Frames)** | **39/39 (100.0%)** | **61/61 (100.0%)** | **30/30 (100.0%)** | **4/4 (100.0%)** | **6/6 (100.0%)** | **0.012ms** |

### Table 2: Blind Evaluation on Untouched Official Amazon MASSIVE (`zh-CN` Test Split)

To provide an honest, zero-cherry-picking external check, `benchmarks/eval_public_massive.py` fetches all **2,974 official test utterances** from [`SetFit/amazon_massive_intent_zh-CN`](https://huggingface.co/datasets/SetFit/amazon_massive_intent_zh-CN) (Amazon MASSIVE, ACL 2023) and evaluates **924 matched unseen utterances** (512 tool intents + 412 non-tool conversational/QA intents) completely blind:

| System | Blind Tool Recall | Blind Non-Tool Kept Fast | Overall Acc | Latency p50 |
|---|---|---|---|---|
| Pure BM25 Baseline (No Gates) | 458/512 (89.5%) | 237/412 (57.5%) | 75.2% | 0.008ms |
| Rules-Only Demo Preset (Unpatched) | 223/512 (43.6%) | **402/412 (97.6%)** | 67.6% | 0.010ms |
| **`llm-tool-router` (`from_tools` BM25 + GateChain)** | **438/512 (85.5%)** | **254/412 (61.7%)** | 74.9% | 0.020ms |

> **What This Blind Eval Proves Honestly:**
> 1. Unpatched hand-written demo regexes have high precision (**97.6%** non-tool retention) but low unseen recall (**43.6%**) — confirming why pure regex alone cannot generalize out-of-the-box.
> 2. Zero-regex `from_tools()` immediately recovers **85.5%** blind recall on unseen official MASSIVE utterances while improving non-tool Fast retention over Pure BM25 (61.7% vs 57.5%) and blocking adversarial negations (**83.3% vs 0.0%** in Table 1).
> 3. Remaining blind misses (e.g., bare song titles like `"突然好想你"` with no action verb) illustrate the exact boundary where **incremental rule patching + optional `[semantic]` probing** take over in production.

```bash
python examples/dual_lane_demo.py
python benchmarks/run_benchmark.py
python benchmarks/compare_baselines.py
python benchmarks/eval_public_massive.py --rows 2974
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
