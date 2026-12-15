# Architecture Deep Dive

## 1. The Core Abstraction: Eligibility Gate, Not Tool Selector

A common architectural mistake is asking a fast local router to select *which* tool to invoke and extract arguments. As the tool catalog grows (especially with dynamic MCP servers), local classifiers become brittle and tightly coupled to tool schemas.

`llm-tool-router` separates concerns cleanly:
- **Router (`<1ms` lexical / `~15ms` optional ONNX)**: Decides only whether the turn is **tool-eligible** (`PLANNER`) or **non-tool** (`DIRECT` / `ABSTAIN`).
- **Planner LLM**: Receives the active tool/MCP schema snapshot, chooses the exact tool(s), validates arguments, and may emit an explicit **reachable abstention** if no tool is actually needed.
- **Fast LLM**: Handles all direct replies AND generates the final persona-grounded spoken summary after tool execution. Planner prose never speaks directly to the user.

## 2. Asymmetric Error Cost Matrix

| Error Direction | User Impact | Recoverable? |
|---|---|---|
| Chat misrouted to `PLANNER` | Extra 1–3s latency | **Yes** — Planner abstains and silently falls back to `FAST`. |
| Tool request dropped to `FAST` | **Feature silently vanishes**; small LLM may hallucinate completion | **No** — irreversible UX failure. |

Every gate in `GateChain` respects this directional invariant.

## 3. Sequential GateChain

1. **Normalization**: NFKC + casefold + punctuation-to-space so full-width/half-width and casing differences never break matching.
2. **Non-Executable Suppression + Clause-Scoped Recovery**:
   - Detects negation, hypotheticals, and past-tense reports.
   - If a mixed sentence contains punctuation (`[，。！？；,.!?;]`), splits by clause and re-evaluates each clause independently, recovering only positive clauses that were already matched before suppression.
3. **Explicit Category Vetoes**: Signals like `no_web` (`"don't search online"`) strip specific categories (`web_search`) without suppressing unrelated actions in the same turn.
4. **Capability Gate**: Derives active categories from OpenAI / MCP tool schemas (`derive_available_categories`), supporting both `STRICT` and `FAIL_OPEN` modes when unclassified custom tools are present.
5. **Knowledge / Capability Question Suppression (with Exemptions)**: Suppresses action categories when the user is asking *how something works* or *whether the assistant has a capability*, while allowing explicit exemptions (e.g., timely news queries).
6. **Zero-Match Fallback Chain**:
   - **Execution Frame Ellipsis Rescue**: If an active `ToolFrame` exists and the utterance looks like an elliptical follow-up (*"那明天呢"*, *"What about tomorrow?"*), stay on `FAST` with a 1-line `frame_hint` instead of paying a Planner round-trip.
   - **Open-Set Cascade**: For Latin/English-dominant turns, run closed-class lexical suppression/chitchat first, then optional single-pass `SemanticLayer` (domain anchor probe + top-M negative-bank density 3-gate + linear non-request head), finally failing safely to `PLANNER`.

## 4. Production Memory Lesson in `ONNXTextEncoder`

In long-running Python servers handling variable-length utterances, ONNX Runtime's default CPU memory arena (`enable_cpu_mem_arena=True`) and memory pattern planner (`enable_mem_pattern=True`) can cause geometric RSS memory growth. `ONNXTextEncoder` explicitly disables both flags by default so tensors are allocated and reclaimed predictably.
