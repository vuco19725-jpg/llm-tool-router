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

### 3. 与主流开源路由仓库的客观对比

我们不做重型 HTTP 推理代理或通用网关，而是专注解决**现有路由普遍缺位的应用层工具资格、否定/子句安全与多轮追问层**：

| 开源项目 | 核心定位 | 否定/假设/知识压制 + 子句回捞 | 多轮执行帧追问救援 | 非对称安全（防工具静默丢失） | 规则兜底单调演进 | 核心依赖 |
|---|---|---|---|---|---|---|
| `lm-sys/RouteLLM` | 强/弱模型问答质量路由 | ❌ | ❌ | ❌（对称质量路由） | ❌ | 重（分类模型/代理） |
| `aurelio-labs/semantic-router` | 纯向量意图/工具分类 | ❌（纯向量易混淆否定） | ❌ | ❌（对称分类） | 弱 | 向量编码器 |
| `vllm-project/semantic-router` | vLLM 推理集群 Rust 网关 | ❌ | ❌ | 弱（偏集群调度） | ❌ | 重（Rust/vLLM 绑定） |
| `Mcp-Dynamic-Router` | MCP 工具 BM25/向量检索 | ❌（BM25 无法判否定） | ❌ | ❌ | 弱 | Sidecar 服务 |
| **`llm-tool-router`** | **双轨工具资格闸门** | **✅ 构造性闸门 + 子句回捞** | **✅ 有界帧百毫秒直答** | **✅ 方向性安全 + 显式弃权** | **✅ 声明式规则 + 回放回归** | **0 依赖（纯 Python）** |

---

## 核心工程观：为什么“用规则兜底”是通用必杀技，而不是技术债

很多 AI 团队存在“模型洁癖”，总希望一切边界都由模型端到端解决。但在真实生产环境里，路由的通用法则恰恰相反：

1. **核心原则**：**宁可用代码和确定性规则持续补齐边界，也绝不让真实线上体验出错。**
2. **服务端成本真相**：即便随着业务演进积累到几千甚至上万条编译后的规则与信号，对服务端而言也只是**亚毫秒级 CPU 与几 MB 内存开销（几乎无关紧要）**，换来的却是真实用户永不踩同一个坑的确定性体验。
3. **通用方法论提醒**：无论你是否采用本框架，**“模型负责开集泛化 + 确定性规则负责兜底 + 每次线上事故回喂为永久回归用例”**都是生产级路由最稳健的演进方式。`llm-tool-router` 的价值，在于通过声明式信号/规则、有序闸门、结构化 `reason_code` 与离线评测工具，让你即便扩展到成千上万条规则，系统依然清晰、可观测、不互相打架。

---

## 快速开始：30 秒零正则冷启动，或自定义精细规则

```bash
# 纯 Python 核心安装（零外部重依赖，词法路由 <1ms）
pip install -e .

# 如需启用本地 ONNX 语义探针与线性判别头
pip install -e ".[semantic]"
```

**方式一（零正则冷启动）**：直接传入你的 OpenAI / MCP `tools` 列表，内置零依赖 BM25 + 默认否定/知识压制闸即刻生效，并用 `prune_tools_by_decision()` 按路由类别裁剪下发给 Planner 的工具表：

```python
from llm_tool_router import RouterBuilder, prune_tools_by_decision

router = RouterBuilder.from_tools(my_openai_or_mcp_tools, tool_to_category=tool_map).build()
d1 = router.route("千万别重启生产服务")            # -> target_lane == "fast"
d2 = router.route("统计昨天的失败订单")            # -> target_lane == "planner"
narrow_tools = prune_tools_by_decision(my_openai_or_mcp_tools, d2, tool_map)
```

**方式二（自定义精细规则）**：以 **DevOps / 数据库查询 / 工单系统** 为例，15 行代码装配自己的领域路由器（也可直接在 `from_tools()` 后链式追加 `.add_signal()/.add_rule()` 兜底）：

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

## 严谨评测：对抗回归基线 vs. 官方公开数据集零修改盲测

为杜绝“自出题拿 100%”的失真印象，我们严格区分**对抗回归验证**与**权威公开集盲测**两张独立报表：

### 表一：确定性与对抗性回归基线（108 案，`benchmarks/bilingual_suite.jsonl`）

用于验证否定、假设、知识问句、复合句分子句回捞与多轮执行帧逻辑（100 案核心 + 8 案显式盲区，**非外部泛化榜分数**）：

| 对比方案 | 工具召回（Zero-FN） | 非工具留存 Fast | 否定/知识问句准确率 | 复合子句回捞 | 执行帧追问救援 | 路由耗时 p50 |
|---|---|---|---|---|---|---|
| 全量直连云端 Planner | 39/39 (100.0%) | 0/61 (0.0%) | 0/30 (0.0%) | 4/4 (100.0%) | 0/6 (0.0%) | 0.000ms |
| 纯 BM25 基线（无闸门） | 39/39 (100.0%) | 22/61 (36.1%) | **0/30 (0.0%)** | 4/4 (100.0%) | 4/6 (66.7%) | 0.008ms |
| `llm-tool-router`（零正则 `from_tools`） | **38/39 (97.4%)** | **47/61 (77.0%)** | **25/30 (83.3%)** | **4/4 (100.0%)** | 4/6 (66.7%) | 0.031ms |
| **`llm-tool-router`（规则 + 闸门 + 帧）** | **39/39 (100.0%)** | **61/61 (100.0%)** | **30/30 (100.0%)** | **4/4 (100.0%)** | **6/6 (100.0%)** | **0.012ms** |

### 表二：官方权威公开数据集零修改盲测（Amazon MASSIVE `zh-CN` 全量测试集）

直接通过 HuggingFace 接口拉取 **Amazon MASSIVE（ACL 2023）** `zh-CN` 官方测试集全部 **2,974 条未见样本**，筛选出 **924 条对应意图样本**（512 条工具意图 + 412 条闲聊/问答意图）执行零修改盲测（`python benchmarks/eval_public_massive.py --rows 2974`）：

| 对比方案 | 盲测工具召回 | 盲测非工具留存 Fast | 总体准确率 | 路由耗时 p50 |
|---|---|---|---|---|
| 纯 BM25 基线（无闸门） | 458/512 (89.5%) | 237/412 (57.5%) | 75.2% | 0.008ms |
| 未补规则的精简演示正则 | 223/512 (43.6%) | **402/412 (97.6%)** | 67.6% | 0.010ms |
| **`llm-tool-router`（`from_tools` BM25 + 闸门）** | **438/512 (85.5%)** | **254/412 (61.7%)** | 74.9% | 0.020ms |

> **真实盲测结论（不遮掩缺陷）**：未补规则的精简正则虽有 **97.6%** 非工具精准率，但盲测泛化召回仅 **43.6%**；改用零正则 `from_tools()` 冷启动后，未见官方语料盲测召回立刻提升至 **85.5%**，且在保持更高非工具留存（61.7% vs 57.5%）的同时把对抗否定准确率从纯 BM25 的 **0% 拉升至 83.3%**；剩余漏召回（如不含动作词的裸歌名 `"突然好想你"`）正是后续按真实流量持续补规则或挂载 `[semantic]` 语义层的精确切入点。

```bash
python examples/dual_lane_demo.py
python benchmarks/run_benchmark.py
python benchmarks/compare_baselines.py
python benchmarks/eval_public_massive.py --rows 2974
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
