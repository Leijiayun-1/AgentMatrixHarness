# Task Semantic Guard

这是一个独立的长程任务语义状态控制模块。它从 `Ai Office.md` 里的思路抽象出来，但不绑定 GDPVal、Stirrup、LangGraph、OpenAI Agents 或任何数据集。

核心目标：

- 在长程任务中显式保存用户约束、关键事实、中间结果和交付物状态。
- 通过版本化 `semantic_delta` 减少每轮重复注入，不反复塞入完整 `<current_state>`、`<recent_evidence>`、`<active_rules>`。
- 当发现任务目标或规则不一致时，生成可操作的 `repair_request`，告诉 agent 具体哪里错、为什么错、依据什么证据、下一步如何更正。
- 将语义状态独立持久化，不依赖对话历史或上下文摘要。

## 模块结构

```text
task_semantic_guard/
  schemas.py       # 框架无关的数据结构
  state_store.py   # state_dict、evidence、快照、版本、stale 传播
  renderer.py      # checkpoint / delta prompt patch 渲染
  decision.py      # auto_patch / targeted_repair / rollback / circuit breaker
  services.py      # Planner / Extractor / Auditor / StructuredLLM 抽象
  session.py       # 每轮 before_turn / after_turn 生命周期
  persistence.py   # JSON 保存和恢复
  policies.py      # 注入频率、审核频率、回滚策略等配置
```

## 最小使用方式

```python
from task_semantic_guard import SemanticGuardSession, TaskSpec, TurnObservation

session = await SemanticGuardSession.create(
    TaskSpec(
        description="Read the uploaded quotes and create a cost comparison report.",
        uploaded_files=["quotes.xlsx"],
        max_turns=20,
    )
)

# 每轮 agent 调用前
patch = session.before_turn(1)
messages.append({"role": "user", "content": patch.text})

# agent 和工具执行后
result = await session.after_turn(
    TurnObservation(
        turn_index=1,
        assistant_text=assistant_text,
        tool_results=[],
    )
)

# 下一轮前只注入增量
patch = session.before_turn(2)
if patch.text:
    messages.append({"role": "user", "content": patch.text})
```

## 与框架的集成边界

框架 adapter 只需要做两件事：

1. 把框架自己的消息、工具结果、文件扫描、finish 校验结果转换成 `TurnObservation`。
2. 把 `before_turn()` 返回的 `PromptPatch.text` 注入到下一轮模型输入。

因此 LangGraph、OpenAI Agents、Stirrup 或其他自研 agent loop 都可以接入同一个核心模块。当前 matrix harness 的 semantic 模式会传入 `LLMPlanner`、`LLMExtractor` 和 `LLMAuditor`：任务开始前生成语义计划，每轮后自动抽取稳定状态并审计规则/状态矛盾。matrix harness 为这些 guard helper 提供独立的 `--guard-model` / `--guard-api-key` / `--guard-base-url` 配置，默认可与主 agent 一样指向 DeepSeek V4。

## 状态更新协议

Agent 可以继续使用 XML 自声明：

```xml
<state_update>
  <variable name="unit_price" value="INR 285"
            category="data_fact" source="quotes.xlsx:Sheet1"/>
  <variable name="total_cost" value="INR 28,500"
            category="intermediate_result"
            derived_from="unit_price,annual_volume"/>
</state_update>
```

如果覆盖旧值：

```xml
<state_update>
  <variable name="total_cost" value="INR 29,302"
            category="intermediate_result"
            update_mode="overwrite"
            reason="Corrected annual volume"
            derived_from="unit_price,annual_volume"/>
</state_update>
```

模块会自动记录历史值，并把依赖该变量的下游变量标记为 `stale`。

## 增量注入

首轮输出完整 checkpoint：

```xml
<semantic_checkpoint version="3" turn="1">
  ...
</semantic_checkpoint>
```

后续普通轮只输出变化：

```xml
<semantic_delta from_version="3" to_version="5" turn="2">
  <state_changes>
    upsert unit_price = INR 285 | category=data_fact | ...
  </state_changes>
</semantic_delta>
```

只有阶段切换、上下文压缩恢复、显式 `force_checkpoint=True` 或配置的周期 checkpoint 才会再次注入完整状态。

## 可解释纠偏

Auditor 返回 `FindingArtifact` 后，模块会生成：

```xml
<repair_request id="repair_f1" rule_id="rule_currency" problem_type="invalid_calculation">
  <expected>Final cost must be calculated in INR.</expected>
  <actual>total_cost was calculated in USD.</actual>
  <diagnosis>The task requires INR but total_cost used a USD unit price without conversion.</diagnosis>
  <repair_instruction>Recompute total_cost using INR or an explicit exchange-rate conversion.</repair_instruction>
</repair_request>
```

这避免了“简单推翻重做”，让 agent 能针对问题修正。

## 验证

在仓库根目录运行：

```bash
PYTHONPATH=update python3 -m unittest discover -s update/tests
```
