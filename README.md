# llm-tool-router

**An asymmetric-safe, dual-lane tool-eligibility router for LLM & voice agents.**

[English](README.md) | [简体中文](README_zh.md) | [Architecture Deep Dive](docs/ARCHITECTURE.md) | [Known Limitations & Roadmap](docs/LIMITATIONS_AND_ROADMAP.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Core Dependencies](https://img.shields.io/badge/core%20deps-0-brightgreen.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why `llm-tool-router`?

Every real-time voice assistant and MCP/tool-calling agent hits the **Tool-Calling vs. Latency/Cost Dilemma**:

| Approach | What Goes Wrong in Real Production |
|---|---|
| **Attach all tools to a Frontier Cloud LLM every turn** | Casual chat (*"How are you?"*, *"Tell me a joke"*) pays full tool-schema prompt overhead, 1.5–4s latency, and high API cost. |
| **Use a smaller LLM as a pre-router** | Adds an extra serial LLM hop (~0.5–1.2s) before generation even starts, and still hallucinates or drops tool intents. |
| **Pure Embedding Router (`semantic-router`, etc.)** | Treats errors symmetrically and struggles with negation (*"don't play music"* vs *"play music"*), hypotheticals (*"what if I take a photo"*), and knowledge questions (*"how does a camera work?"*). |
| **`llm-tool-router` (Dual-Lane Eligibility Gate)** | **Does NOT pick tools.** Decides in `<1ms` (lexical) / `~15ms` (optional ONNX) whether a turn is **tool-eligible (`PLANNER`)** or **fast direct (`FAST`)**, with **asymmetric safety** (uncertain turns degrade to `PLANNER`, never silently dropping tools). |

---

## Architecture Overview

```mermaid
flowchart TD
    U[User Utterance] --> R[ToolEligibilityRouter<br/>Local, Zero Network Calls]
    R --> G1[1. Lexical Signals & Rules<br/>Multi-intent, <0.5ms]
    G1 --> G2[2. Sequential GateChain<br/>Negation / Hypothetical / Knowledge<br/>+ Clause-Scoped Recovery + Capability Gate]
    G2 --> G3{Eligible Rules<br/>Survive?}
    G3 -- Yes --> P[PLANNER Lane<br/>Cloud LLM + Tool/MCP Schemas]
    G3 -- No --> F1{Active Execution Frame<br/>+ Ellipsis Follow-up?}
    F1 -- Yes --> FAST_HINT[FAST Lane + 1-line Frame Hint<br/>e.g. 'What about tomorrow?' -> ~200ms]
    F1 -- No --> OS{Open-Set Language<br/>e.g. English?}
    OS -- No --> FAST[FAST Lane<br/>Local Small LLM Direct Reply]
    OS -- Yes --> SEM[3. Open-Set Cascade<br/>Closed-Class Lexical -> Single-Pass ONNX Probe<br/>+ Negative-Bank 3-Gate + Linear Non-Request Head]
    SEM -- Confident Non-Request --> FAST
    SEM -- Domain Hit / Uncertain / Degraded --> P
    P --> AB{Planner Emits<br/>tool_calls?}
    AB -- No / Abstain --> FAST
    AB -- Yes --> EXEC[Execute Tools & Record Frame] --> SUM[FAST Lane Summary<br/>Persona + Grounded Facts]
```

### Core Design Principles

1. **Asymmetric Safety (Directional Fail-Safe)**: False-positive (chat sent to Planner) = slow but recoverable via Planner abstention fallback. False-negative (tool request sent to Fast) = **broken feature + hallucinated "Done!"**. Every uncertain or degraded branch fails toward `PLANNER`.
2. **Constructive Gates First, Statistical Models Second**: Negation (*"don't..."*), hypotheticals (*"if..."*), past-tense reports (*"already..."*), and knowledge questions (*"how does... work?"*) are handled deterministically with **clause-scoped recovery** (*"Play music, don't search the web"* rescues `media` while vetoing `web_search`).
3. **Zero-Latency Ellipsis Rescue via Execution Frames**: A bounded, monotonic-TTL `ToolFrameStore` records recent tool calls and normalized slots so follow-ups like *"What about tomorrow?"* stay on the Fast lane with a 1-line context hint instead of paying a 4s Planner round-trip.
4. **Single-Pass Optional Semantic Layer**: Core package has **zero heavy dependencies**. When `[semantic]` is enabled, the utterance is encoded **once** and shared across both the domain anchor probe (with top-M negative-corpus density rejection) and the binary logistic non-request head — avoiding duplicate ONNX inference overhead.
5. **100% Observable & Replayable**: Every `RouteDecision` carries structured `reason_codes`, `matched_rule_ids`, `suppressed_rule_ids`, and `latency_ms`. Any production misroute becomes a permanent JSONL regression test.

---

## Installation

```bash
# Pure-Python core (zero external dependencies, <1ms lexical routing)
pip install -e .

# With optional local ONNX Int8 semantic probe & linear gate
pip install -e ".[semantic]"
```

---

## Quickstart

```python
from llm_tool_router import build_bilingual_assistant_router

router = build_bilingual_assistant_router()

print(router.route("帮我查一下上海明天的天气").target_lane)       # -> "planner"
print(router.route("别放歌了，太吵了").target_lane)             # -> "fast"
print(router.route("播放一首轻音乐，先别联网搜索").categories)   # -> frozenset({'media'})
print(router.route("Don't play music right now").target_lane)  # -> "fast"
print(router.route("Check weather in Tokyo").target_lane)      # -> "planner"
```

Run the zero-API-key **Dual-Lane Orchestrator Demo** (Fast LLM + Planner LLM + Reachable Abstention + Execution Frames):

```bash
python examples/dual_lane_demo.py
```

Run the bundled **Bilingual Offline Benchmark & Known-Limitation Audit**:

```bash
python benchmarks/run_benchmark.py
```

---

## Known Limitations (Transparent by Design)

Rather than claiming "99% accuracy everywhere," we explicitly document where the current v0.1 architecture falls short and track those exact cases in `benchmarks/bilingual_suite.jsonl` (`"known_limitation": true`):

### Chinese Path Limitations (Deterministic Lexical Ceiling)
- **Zero lexical generalization**: Implicit tool intents without explicit trigger words (e.g., *"上海和成都哪个更热"* — weather comparison with no `"天气"` keyword) miss the lexical rules and fall to `ABSTAIN` (Fast lane).
- **Unpunctuated ASR clauses**: Clause-scoped recovery splits on punctuation (`[，。！？；,.!?;]`). Long, unpunctuated ASR transcripts containing a trailing negation (e.g., *"播放轻音乐但是千万不要联网搜索"*) can still be suppressed as a whole.
- **No Chinese lightweight semantic second-catch yet**: Planned in Roadmap (`zh_semantic_gate`).

### English / Open-Set Path Limitations (Frozen Encoder + Linear Head Ceiling)
- **Open-tail chitchat tax without semantic head**: Without an attached semantic/linear gate, long-tail English chitchat not matched by closed-class lexical filters safely falls back to `PLANNER` (paying one extra planner hop before abstention fallback).
- **Capability Miss on frozen encoders**: Frozen sentence embeddings struggle to distinguish same-verb, out-of-capability object requests (e.g., *"find a board game"* vs *"find an album"*).
- **Polite indirect requests**: Linear non-request classifiers can mislearn overly polite phrasing (*"Would you mind checking..."*) as non-requests unless balanced in training data.

See **[docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md)** for full details and open contribution targets!

---

## License

MIT License — see [LICENSE](LICENSE).
