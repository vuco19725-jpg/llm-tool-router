# llm-tool-router

**领域无关、非对称安全的双轨 LLM 工具资格路由器（适用于 AI Agent / MCP / 实时语音助手）。**

[English](README.md) | [简体中文](README_zh.md) | [架构详解](docs/ARCHITECTURE.md) | [已知不足与演进路线](docs/LIMITATIONS_AND_ROADMAP.md)

---

## 为什么做 `llm-tool-router`？

无论你做的是 **DevOps 运维助手、SQL/BI 问数、客服工单 Agent、MCP 宿主还是实时语音助手**，只要接入了外部工具调用，都会撞上同一个核心矛盾——**“工具调度能力”与“实时延迟/算力成本”难以兼得**：

| 常见方案 | 在真实线上场景的痛点 |
|---|---|
| **每轮全量挂工具直连云端大模型** | 非工具轮（闲聊、原理咨询、明确拒绝操作）也要承担完整工具 Schema 提示词开销、1.5–4 秒延迟与高昂 Token 费用。 |
| **前置一个小模型（LLM）做路由** | 串行增加一层 0.5–1.2 秒推理延迟，且小模型依然会出现漏判工具或幻觉。 |
| **纯向量语义路由（如 Semantic Router）** | 对称分类且纯向量分不清**否定**（“别重启服务” vs “重启服务”）、**假设**（“如果删库会怎样”）与**知识问句**（“主从复制原理是什么”）；一旦漏判，工具功能直接消失。 |
| **`llm-tool-router`（双轨工具资格闸门）** | **领域无关、工具无关、只判资格不抢选工具。** 纯本地 `<1ms`（词法）/`~15ms`（可选 ONNX）决定走 **Fast 直答车道** 还是 **Planner 工具车道**，遵循**非对称安全原则**——拿不准永远退向更慢但安全的 Planner，绝不让功能静默消失。 |

---

## 核心设计思想

1. **方向性安全（代价不对称）**：闲聊误进 Planner = 慢一点但可通过弃权机制救回 Fast；工具请求误掉 Fast = **当轮功能消失且小模型可能胡编“已办好”**。因此所有不确定与降级路径默认倒向 Planner。
2. **领域无关与高可扩展**：核心引擎**零硬编码工具名、零硬编码业务域、零外部重依赖**。支持通过 `RouterBuilder` 声明任意业务域规则、通过 `derive_available_categories()` 对接任意 OpenAI / MCP `tools` schema、通过单方法 `TextEncoder` 协议接入任意向量模型。
3. **构造性闸门先行，统计模型增强**：否定、假设、过去时转述、知识/能力询问均由确定性词法闸门一票否决；针对复合句提供**子句级回捞**（仅否决否定子句，保留同句中的有效动作子句）。
4. **执行帧（Execution Frame）省略式追问救援**：用带单调时钟 TTL 与容量上限的 `ToolFrameStore` 记录近期工具调用与归一化槽位，把短追问留在 Fast 车道百毫秒直答，省去云端往返。
5. **单次编码的可选语义插件**：启用 `[semantic]` 后，一句话只跑**一次**编码并同时复用于域锚点探针（含 Top-M 负样本库密度拒识三闸）与二分类线性非请求判别头，避免重复推理开销。

---

## 快速开始：零门槛接入任意业务工具域

```bash
# 纯 Python 核心安装（零外部重依赖，词法路由 <1ms）
pip install -e .

# 如需启用本地 ONNX 语义探针与线性判别头
pip install -e ".[semantic]"
```

下面以 **DevOps / 数据库查询 / 工单系统** 为例，15 行代码即可装配自己的领域路由器：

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

运行自定义领域示例、真实 OpenAI/DeepSeek/Qwen 兼容接入示例，或对自定义路由器跑离线日志评测：

```bash
python examples/custom_domain_devops.py
python examples/openai_compatible_example.py
llm-tool-router-eval my_logs.jsonl --router examples.custom_domain_devops:build_ops_router
```

如需挂载可选的本地 ONNX 语义探针与线性非请求判别头（支持如 `all-MiniLM-L6-v2` 量化 ONNX 模型目录）：

```python
from llm_tool_router import ONNXTextEncoder, SemanticLayer

encoder = ONNXTextEncoder("./models/all-MiniLM-L6-v2-onnx")  # 含 model_quantized.onnx 与 tokenizer.json
semantic = SemanticLayer(
    encoder=encoder,
    domain_anchors={"sql_query": ["query database", "count yesterday orders"]},
    domain_to_category={"sql_query": "database"},
    negative_corpus=["how are you doing today", "tell me a joke"],
)
# 通过 RouterBuilder().with_semantic_layer(semantic) 注入
```

---

## 参考示例与评测基准（以智能语音助手为例）

为了在具体、对延迟极度敏感的真实场景下直观验证架构有效性，仓库额外内置了一套**智能助手参考预设包**（以天气、媒体、搜索、设备控制为例）以及零 API Key 的双轨编排 Demo 与离线评测集：

> **说明**：天气/音乐/拍照/搜索**仅作为演示架构有效性的参考用例**，本路由引擎本身不绑定任何特定工具列表。

```bash
# 运行零 API Key 的双轨编排 Demo（Fast + Planner + 弃权回落 + 执行帧追问）
python examples/dual_lane_demo.py

# 运行中英双语离线基准评测与已知局限性复现
python benchmarks/run_benchmark.py
```

---

## 坦诚展示：当前架构的已知不足（v0.1）

我们不隐藏缺陷，所有已知盲区均显式收录在 `benchmarks/bilingual_suite.jsonl`（标记 `known_limitation: true`）中，作为后续开源迭代与社区贡献的公开靶点：

- **中文路径当前不足（确定性规则天花板）**：
  1. **零泛化盲区**：不含显式锚点词的隐晦工具意图会漏过词法层落入 Fast；
  2. **无标点长句的子句回捞局限**：子句回捞依赖标点切分，语音识别产出的无标点长句仍可能被句尾否定整句压制；
  3. 尚未实现中文轻量语义二捕层（已纳入 Roadmap）。
- **英文 / 开集路径当前不足（冻结编码器 + 线性头天花板）**：
  1. 未挂载语义/线性判别头时，词法封闭类未覆盖的长尾英文闲聊为保零漏召回，会多付一跳 Planner 延迟再经弃权回落；
  2. 冻结向量编码器难以区分“同动词、不同对象类型”的能力越界（Capability Miss）；
  3. 线性判别头在训练样本不均衡时，容易将高礼貌度间接请求误判为非请求。

完整分析与改进计划见 **[docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md)**。欢迎提 Issue 与 PR 一起打磨！
