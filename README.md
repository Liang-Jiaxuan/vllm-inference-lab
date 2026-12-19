# vllm-inference-lab

在单卡上测量 vLLM 离线吞吐，并检查工具参数的 JSON Schema 是否通过。

## 当前状态

2026-12-18 的运行记录在 `data/runs/20261218/20261218T183338/`（离线吞吐）和 `data/runs/20261218/20261218T200748/`（工具参数）。设置是 Qwen2.5-0.5B-Instruct、50 条 Prompt、每条最多 100 个新 token。

- Transformers 串行：109.13203287124634 秒，0.45816062144640757 QPS，41.44520981604203 token/s
- Transformers batch=8：17.746238946914673 秒，2.817498409075175 QPS，256.33600525765945 token/s
- vLLM 离线批量：1.770401954650879 秒，28.242173969955843 QPS，2553.0925268840083 token/s

两个工具各 50 个用例、三种模式共 300 次调用。完整 Schema 通过数是裸 Prompt 72/100，`response_format` 73/100，`guided_json` 100/100。

2026-06-30 的吞吐在 `data/runs/20260630-20260701/20260630/`，2026-07-01 的工具参数在 `data/runs/20260630-20260701/20260701/`。与 2026-12-18 是同一种设置下的另一次测量。说明见 [2026-06-30 和 2026-07-01 的运行](docs/run-2026-06-30.md)，这次运行见 [2026-12-18 的运行](docs/run-2026-12-18.md)。还没做的方向见 [docs/NEXT.md](docs/NEXT.md)。

## 运行测试

骨架测试不加载模型。在仓库根目录执行：

```bash
export PYTHONPATH=src
python -m unittest discover -s tests
```

设计决策见 [docs/DECISIONS.md](docs/DECISIONS.md)。
