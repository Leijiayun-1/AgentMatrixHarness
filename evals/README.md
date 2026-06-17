# Evals Layout

Only benchmark data and evaluator tools live here.

```text
evals/
  dataset/
    agentif_oneday/                 # AgentIF-OneDay benchmark data
    gdpval/                         # GDPVal parquet files and attachments
  tool/
    agentif_oneday_llm_as_judge/    # AgentIF-OneDay llm_score judge utilities
```

`evals/dataset/*` is for immutable local benchmark data.
`evals/tool/*` is for evaluator/tooling code used by the harness.

Do not put run outputs here. Use `matrix_outputs/` or another explicit output directory for experiment results and judge outputs.
