# llm-tool-router

**A domain-agnostic, asymmetric-safe dual-lane tool-eligibility router for LLM, MCP, and voice agents.**

[English](README.md) | [简体中文](README_zh.md) | [Architecture Deep Dive](docs/ARCHITECTURE.md) | [Known Limitations & Roadmap](docs/LIMITATIONS_AND_ROADMAP.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Core Dependencies](https://img.shields.io/badge/core%20deps-0-brightgreen.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why `llm-tool-router`?

Every tool-calling LLM agent (voice assistants, DevOps copilots, SQL/BI bots, customer support, MCP hosts) hits the **Tool-Calling vs. Latency/Cost Dilemma**:

| Approach | What Goes Wrong in Real Production |
|---|---|
| **Attach all tools to a Frontier Cloud LLM every turn** | Non-tool turns (*"How does X work?"*, *"Thanks"*, *"Don't restart prod"*) pay full tool-schema prompt overhead, 1.5–4s latency, and high API cost. |
| **Use a smaller LLM as a pre-router** | Adds an extra serial LLM hop (~0.5–1.2s) before generation even starts, and still hallucinates or drops tool intents. |
| **Pure Embedding Router (`semantic-router`, etc.)** | Treats errors symmetrically and struggles with negation (*"don't restart service"* vs *"restart service"*), hypotheticals (*"what if we drop..."*), and knowledge questions (*"how does replication work?"*). |
| **`llm-tool-router` (Dual-Lane Eligibility Gate)** | **Domain-agnostic & tool-agnostic.** Decides in `<1ms` (lexical) / `~15ms` (optional ONNX) whether a turn is **tool-eligible (`PLANNER`)** or **fast direct (`FAST`)**, with **asymmetric safety** (uncertain turns degrade to `PLANNER`, never silently dropping tools). |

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

### Core Design Principles

1. **Asymmetric Safety (Directional Fail-Safe)**: False-positive (chat sent to Planner) = slow but recoverable via Planner abstention fallback. False-negative (tool request sent to Fast) = **broken feature + hallucinated completion**. Every uncertain or degraded branch fails toward `PLANNER`.
2. **Constructive Gates First, Statistical Models Second**: Negation, hypotheticals, past-tense reports, and knowledge questions are handled deterministically with **clause-scoped recovery** (in a mixed sentence, only the negated clause is vetoed while the valid action clause is rescued).
3. **Zero-Latency Ellipsis Rescue via Execution Frames**: A bounded, monotonic-TTL `ToolFrameStore` records recent tool calls and normalized slots so elliptical follow-ups stay on the Fast lane with a 1-line context hint instead of paying a full Planner round-trip.
4. **Domain-Agnostic & Extensible by Design**: The core engine has **zero hardcoded tool names or categories** and **zero external dependencies**. Plug in any domain via `RouterBuilder`, any OpenAI/MCP tool schema via `derive_available_categories()`, and any embedding backend via the 1-method `TextEncoder` protocol.
5. **Single-Pass Optional Semantic Layer**: When `[semantic]` is enabled, the utterance is encoded **once** and shared across both the domain anchor probe (with top-M negative-corpus density rejection) and the binary logistic non-request head — avoiding duplicate ONNX inference overhead.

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

Run this standalone custom-domain example:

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
# Run the zero-API-key Dual-Lane Orchestrator demo (Fast + Planner + Abstention + Frames)
python examples/dual_lane_demo.py

# Run the offline bilingual benchmark & known-limitation audit
python benchmarks/run_benchmark.py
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
