# llm-tool-router

**领域无关、非对称安全的双轨 LLM 工具资格路由器（适用于 AI Agent / MCP / 实时语音助手）。**

[English](README.md) | [简体中文](README_zh.md) | [架构与系统思想](docs/ARCHITECTURE.md) | [已知不足与演进路线](docs/LIMITATIONS_AND_ROADMAP.md)

[![CI](https://github.com/vuco19725-jpg/llm-tool-router/actions/workflows/ci.yml/badge.svg)](https://github.com/vuco19725-jpg/llm-tool-router/actions/workflows/ci.yml)

---

## 为什么需要 `llm-tool-router`？

### 1. 把多高的复杂度，降到了什么层级？

在接入多个 OpenAI / MCP 工具的 Agent 系统里，如果每轮对话都把完整工具表喂给云端大模型，**60%–85% 根本不需要调工具的轮次**都在陪跑最重的一条推理链路。`llm-tool-router` 的核心价值，是把运行时的复杂度逐层降维：

| 维度 | 传统全量上云 / LLM 前置路由 | 引入 `llm-tool-router` 后 |
|---|---|---|
| **路由判定复杂度** | 串行一次 LLM 推理（`500–1,200ms`，吃 GPU/API、概率不可控） | **纯本地词法闸门（`~0.01–0.5ms` CPU、零网络）** + 可选单次冻结 ONNX（`~15ms` CPU） |
| **非工具轮执行复杂度** | 携带完整工具 Schema 预填 + 云端大模型推理（`1.5–4s`，`10x–60x` Token 成本） | **无工具表 Fast 小模型直答（`~200–400ms`）** |
| **多轮省略追问复杂度** | 重进云端 Planner 甚至误重调工具（`2–4s`） | **有界执行帧提示留在 Fast 车道直答（`~200ms`）** |
| **否定/知识问句安全** | 纯向量分不清“别重启”和“重启”；大模型仍可能误触发危险工具 | **确定性一票否决压制闸 + 复合句分子句回捞** |
| **线上 Bad Case 修复成本** | 重训模型或大改全局 Prompt（按天计、概率性、容易修东坏西） | **补 1 条声明式规则 + 1 条 JSONL 回归用例（分钟级、确定性、单调提升）** |

### 2. 适用场景（以及哪些场景不需要用）

**高收益适用场景**（高频交互、非工具轮占比高、对延迟/成本或误操作敏感的系统）：
- **实时语音助手与智能硬件**：严格要求秒级内响应，普通闲聊必须绕过云端规划，但真实操作指令绝不允许静默漏掉；
- **多工具 MCP 宿主与企业级 Copilot（DevOps / SQL 问数 / BI / CRM）**：挂有 10–100+ 工具，既要省掉全量 Schema 预填开销，又要杜绝“别重启生产 / 如果删库会怎样”误触高危工具；
- **智能客服与混合知识问答**：把常规咨询与闲聊留在 Fast 车道，只在查订单、建工单、退款等动作轮才切入 Planner。

**不适用场景**：离线批处理任务，或者每条请求都 100% 必须调用工具且不敏感于 2–4 秒延迟的单功能流水线。

---

## 核心工程观：为什么“用规则兜底”是通用必杀技，而不是技术债

很多 AI 团队存在“模型洁癖”，总希望一切边界都由模型端到端解决。但在真实生产环境里，路由的通用法则恰恰相反：

1. **核心原则**：**宁可用代码和确定性规则持续补齐边界，也绝不让真实线上体验出错。**
2. **服务端成本真相**：即便随着业务演进积累到几千甚至上万条编译后的规则与信号，对服务端而言也只是**亚毫秒级 CPU 与几 MB 内存开销（几乎无关紧要）**，换来的却是真实用户永不踩同一个坑的确定性体验。
3. **通用方法论提醒**：无论你是否采用本框架，**“模型负责开集泛化 + 确定性规则负责兜底 + 每次线上事故回喂为永久回归用例”**都是生产级路由最稳健的演进方式。`llm-tool-router` 的价值，在于通过声明式信号/规则、有序闸门、结构化 `reason_code` 与离线评测工具，让你即便扩展到成千上万条规则，系统依然清晰、可观测、不互相打架。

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

## 参考示例与实测基准（以智能语音助手为例）

为了在具体、对延迟极度敏感的真实场景下直观验证架构有效性，仓库额外内置了一套**智能助手参考预设包**（以天气、媒体、搜索、设备控制为例）以及零 API Key 的双轨编排 Demo 与离线评测集：

> **说明**：天气/音乐/拍照/搜索**仅作为演示架构有效性的参考用例**，本路由引擎本身不绑定任何特定工具列表。

```bash
python examples/dual_lane_demo.py
python benchmarks/run_benchmark.py
```

实测输出：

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

## 坦诚展示：当前架构的已知不足（v0.1）

所有已知盲区均显式收录在 `benchmarks/bilingual_suite.jsonl`（标记 `known_limitation: true`）中，作为后续开源迭代与社区贡献的公开靶点：

- **中文路径当前不足（确定性规则天花板）**：
  1. **零泛化盲区**：不含显式锚点词的隐晦工具意图会漏过词法层落入 Fast；
  2. **无标点长句的子句回捞局限**：子句回捞依赖标点切分，语音识别产出的无标点长句仍可能被句尾否定整句压制；
  3. 尚未实现中文轻量语义二捕层（已纳入 Roadmap）。
- **英文 / 开集路径当前不足（冻结编码器 + 线性头天花板）**：
  1. 未挂载语义/线性判别头时，词法封闭类未覆盖的长尾英文闲聊为保零漏召回，会多付一跳 Planner 延迟再经弃权回落；
  2. 冻结向量编码器难以区分“同动词、不同对象类型”的能力越界（Capability Miss）；
  3. 线性判别头在训练样本不均衡时，容易将高礼貌度间接请求误判为非请求。

完整分析与改进计划见 **[docs/LIMITATIONS_AND_ROADMAP.md](docs/LIMITATIONS_AND_ROADMAP.md)**。欢迎提 Issue 与 PR 一起打磨！
