# llm-tool-router

**面向实时语音与 AI Agent 的非对称安全、双轨工具资格路由器。**

[English](README.md) | [简体中文](README_zh.md) | [架构详解](docs/ARCHITECTURE.md) | [已知不足与演进路线](docs/LIMITATIONS_AND_ROADMAP.md)

---

## 为什么做 `llm-tool-router`？

所有需要调用外部工具（MCP / Function Calling）的实时语音助手与 Agent，都会撞上同一个核心矛盾——**“工具调度能力”与“实时延迟/算力成本”难以兼得**：

| 常见方案 | 在真实线上场景的痛点 |
|---|---|
| **每轮全量挂工具直连云端大模型** | 普通闲聊（“你好呀”“讲个笑话”）也要承担完整的工具 Schema 提示词开销、1.5–4 秒延迟与高昂 Token 费用。 |
| **前置一个小模型（LLM）做路由** | 串行增加一层 0.5–1.2 秒推理延迟，且小模型依然会出现漏判工具或幻觉。 |
| **纯向量语义路由（如 Semantic Router）** | 对称分类且纯向量分不清**否定**（“别放歌” vs “放歌”）、**假设**（“如果拍照会怎样”）与**知识问句**（“拍照原理是什么”）；一旦漏判，工具功能直接消失。 |
| **`llm-tool-router`（双轨工具资格闸门）** | **只判资格，不抢选工具。** 纯本地 `<1ms`（词法）/`~15ms`（可选 ONNX）决定走 **Fast 直答车道** 还是 **Planner 工具车道**，遵循**非对称安全原则**——拿不准永远退向更慢但安全的 Planner，绝不让功能静默消失。 |

---

## 核心设计思想

1. **方向性安全（代价不对称）**：闲聊误进 Planner = 慢一点但可通过弃权机制救回 Fast；工具请求误掉 Fast = **当轮功能消失且小模型可能胡编“已办好”**。因此所有不确定与降级路径默认倒向 Planner。
2. **构造性闸门先行，统计模型增强**：否定、假设、过去时转述、知识/能力询问均由确定性词法闸门一票否决；针对复合句提供**子句级回捞**（“播放一首轻音乐，先别联网搜索”仅否决联网搜索、保留播放音乐）。
3. **执行帧（Execution Frame）省略式追问救援**：用带单调时钟 TTL 与容量上限的 `ToolFrameStore` 记录近期工具调用和归一化槽位，把“那明天呢 / What about tomorrow?”直接以一行上下文提示留在 Fast 车道百毫秒直答，省去 4 秒云端往返。
4. **单次编码的可选语义插件**：核心包**零重依赖**；启用 `[semantic]` 后，一句话只跑**一次**编码并同时复用于域锚点探针（含 Top-M 负样本库密度拒识三闸）与二分类线性非请求判别头，避免重复推理开销。
5. **全链路可观测与离线回放**：每次判决返回结构化 `reason_codes`、`matched_rule_ids`、`suppressed_rule_ids` 与 `latency_ms`，支持将线上误路由一键沉淀为 JSONL 永久回归用例。

---

## 快速开始

```bash
# 纯 Python 核心安装（零外部重依赖，词法路由 <1ms）
pip install -e .

# 如需启用本地 ONNX 语义探针与线性判别头
pip install -e ".[semantic]"
```

```python
from llm_tool_router import build_bilingual_assistant_router

router = build_bilingual_assistant_router()

print(router.route("帮我查一下上海明天的天气").target_lane)       # -> "planner"
print(router.route("别放歌了，太吵了").target_lane)             # -> "fast"
print(router.route("播放一首轻音乐，先别联网搜索").categories)   # -> frozenset({'media'})
print(router.route("Don't play music right now").target_lane)  # -> "fast"
print(router.route("Check weather in Tokyo").target_lane)      # -> "planner"
```

运行零 API Key 的双轨编排 Demo 与中英双语评测基准：

```bash
python examples/dual_lane_demo.py
python benchmarks/run_benchmark.py
```

---

## 坦诚展示：当前架构的已知不足（v0.1）

我们不隐藏缺陷，所有已知盲区均显式收录在 `benchmarks/bilingual_suite.jsonl`（标记 `known_limitation: true`）中，作为后续开源迭代与社区贡献的公开靶点：

- **中文路径当前不足（确定性规则天花板）**：
  1. **零泛化盲区**：不含显式锚点词的隐晦工具意图（如“上海和成都哪个更热”，未出现“天气/温度”词）会漏过词法层落入 Fast；
  2. **无标点长句的子句回捞局限**：子句回捞依赖标点切分，语音识别产出的无标点长句（如“播放轻音乐但是千万不要联网搜索”）仍可能被句尾否定整句压制；
  3. 尚未实现中文轻量语义二捕层（已纳入 Roadmap）。
- **英文 / 开集路径当前不足（冻结编码器 + 线性头天花板）**：
  1. 未挂载语义/线性判别头时，词法封闭类未覆盖的长尾英文闲聊为保零漏召回，会多付一跳 Planner 延迟再经弃权回落；
  2. 冻结向量编码器难以区分“同动词、不同对象类型”的能力越界（Capability Miss）；
  3. 线性判别头在训练样本不均衡时，容易将高礼貌度间接请求（如 `"Would you mind checking..."`）误判为非请求。

完整分析与改进计划见 **[docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md)**。欢迎提 Issue 与 PR 一起打磨！
