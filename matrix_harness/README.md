# Matrix Harness

统一的 2 x 3 x 2 实验入口：

```text
datasets:   agentifoneday | gdpval
frameworks: stirrup | langgraph | openai_agents
guard:      off | semantic
```

当前已经实现并验证：

```text
agentifoneday + stirrup + guard off/semantic
gdpval        + stirrup + guard off/semantic
agentifoneday + langgraph + guard off/semantic
gdpval        + langgraph + guard off/semantic
agentifoneday + openai_agents + guard off/semantic
gdpval        + openai_agents + guard off/semantic
```

其中 `langgraph` 和 `openai_agents` adapter 使用本地 `code_exec`/`finish` 工具协议，当前要求加 `--local`。`semantic` 模式会在每次模型调用前注入 `update/task_semantic_guard` 产生的状态 patch，并把模型/tool 观察反馈回 guard。

## 依赖

```bash
cd /Users/sgyk/Desktop/AgentHarness
conda activate agent

pip install -e update
pip install -e "matrix_harness[stirrup,langgraph,openai-agents]"
```

本地已经在 `agent` 环境安装过：

```text
langgraph
openai-agents
```

## 运行

```bash
cd /Users/sgyk/Desktop/AgentHarness
conda activate agent

PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset agentifoneday \
  --framework stirrup \
  --guard semantic \
  --dataset-dir /Users/sgyk/Desktop/AgentHarness/AgentIF-OneDay \
  --task-ids-file matrix_harness/task_lists/agentif_task17_20.txt \
  --local \
  --output-dir matrix_outputs
```

GDPVal smoke：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset gdpval \
  --framework stirrup \
  --guard semantic \
  --dataset-dir /Users/sgyk/Desktop/AgentHarness/gdpval \
  --task-ids-file matrix_harness/task_lists/gdpval_smoke.txt \
  --local \
  --output-dir matrix_outputs
```

跑 Stirrup 的 baseline vs semantic：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness sweep \
  --datasets agentifoneday,gdpval \
  --frameworks stirrup \
  --guards off,semantic \
  --max-tasks 1 \
  --local \
  --output-dir matrix_outputs/smoke
```

跑完整 2 x 3 x 2 矩阵的 smoke：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness sweep \
  --datasets agentifoneday,gdpval \
  --frameworks stirrup,langgraph,openai_agents \
  --guards off,semantic \
  --agentifoneday-dir /Users/sgyk/Desktop/AgentHarness/AgentIF-OneDay \
  --gdpval-dir /Users/sgyk/Desktop/AgentHarness/gdpval \
  --max-tasks 1 \
  --local \
  --output-dir matrix_outputs/full_matrix_smoke
```

单跑 GDPVal + LangGraph + semantic：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset gdpval \
  --framework langgraph \
  --guard semantic \
  --dataset-dir /Users/sgyk/Desktop/AgentHarness/gdpval \
  --task-ids-file matrix_harness/task_lists/gdpval_smoke.txt \
  --local \
  --output-dir matrix_outputs
```

单跑 GDPVal + OpenAI Agents SDK + semantic：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset gdpval \
  --framework openai_agents \
  --guard semantic \
  --dataset-dir /Users/sgyk/Desktop/AgentHarness/gdpval \
  --task-ids-file matrix_harness/task_lists/gdpval_smoke.txt \
  --local \
  --output-dir matrix_outputs
```

## 输出结构

```text
matrix_outputs/
  {dataset}/
    {framework}/
      guard_{off|semantic}/
        runs/
          {task_id}/
            reference/
            trajectory.jsonl
            semantic_state.json
            guard_metadata.json
            framework_metadata.json
            result.json
            output files...
        results.jsonl
        summary.json
```

AgentIF-OneDay 会额外写：

```text
judge_input/
  questions.jsonl
  answers.jsonl
  Attachments/
```

## Adapter 边界

- `datasets/*` 只负责本地数据读取、输入附件准备、任务 prompt 构造和评测输入格式。
- `frameworks/*` 只负责调用具体 agent 框架并返回统一 `RunResult`。
- `guard/*` 只负责把 `update/task_semantic_guard` 包装成可选插件。
- `core/*` 定义统一数据结构、runner 和 summary。
