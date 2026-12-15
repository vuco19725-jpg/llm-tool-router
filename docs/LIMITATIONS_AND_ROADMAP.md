# Known Limitations & Open Roadmap

`llm-tool-router` is built around **honest boundary engineering**: every routing layer has a well-defined ceiling, and documenting failure modes openly is the only way to improve them systematically.

## 1. Chinese Path Limitations

| ID | Limitation | Concrete Example | Why It Happens | Planned Mitigation |
|---|---|---|---|---|
| `ZH-1` | Implicit tool intents without trigger keywords | `"上海和成都哪个更热"` | Deterministic lexical rules have zero semantic generalization | Lightweight Chinese semantic second-catch (`zh_semantic_gate`) with strict negative-bank guard |
| `ZH-2` | Unpunctuated mixed clauses from ASR | `"播放轻音乐但是千万不要联网搜索"` | Clause-scoped recovery currently splits on punctuation only | Conjunction-aware clause splitting (`但是 / 不过 / 顺便 / 然后`) |
| `ZH-3` | Ambiguous short fragments | `"看看这是什么"` | Could be camera capture, screen vision, or casual commentary | Context-aware disambiguation using active modality & session state |

## 2. English / Open-Set Path Limitations

| ID | Limitation | Concrete Example | Why It Happens | Planned Mitigation |
|---|---|---|---|---|
| `EN-1` | Open-tail chitchat latency tax without semantic head | `"I really enjoyed watching the sunset today"` | Without a trained linear non-request head, open-set utterances safely default to `PLANNER` | Ship a reproducible training script & public benchmark weights for `LinearNonRequestHead` |
| `EN-2` | Capability Miss on frozen embeddings | `"Find a strategy board game"` vs `"Find a jazz album"` | Frozen sentence encoders cluster by verb (`find`) more strongly than supported object types | Lightweight object-slot / tool-schema reranker or hybrid lexical-object constraints |
| `EN-3` | Polite indirect requests misclassified by linear head | `"Would you mind checking the weather?"` | Imbalanced non-request training sets correlate politeness markers with chitchat | Hard-negative polite-request augmentation in linear head calibration |

## 3. Roadmap

- **v0.1.0 (Current)**: Zero-dependency core engine, declarative `RouterBuilder`, bilingual presets, single-pass `SemanticLayer` (fixing duplicate ONNX encoding), bounded `ToolFrameStore` with active pruning, `DualLaneOrchestrator`, and offline JSONL replay CLI.
- **v0.2.0**: Conjunction-aware clause splitting for unpunctuated ASR (`ZH-2`), YAML rule loader, and reproducible `LinearNonRequestHead` calibration script.
- **v0.3.0**: Optional lightweight Chinese semantic second-catch (`ZH-1`) and MCP server middleware integration example.
