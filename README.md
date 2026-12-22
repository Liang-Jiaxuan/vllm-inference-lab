# vllm-inference-lab

在单卡上测量 vLLM 离线吞吐，并检查工具参数的 JSON Schema 和语义是否通过。

## 当前状态

2026-12-19 的离线吞吐在 `data/runs/20261219/20261219T190922/`。设置是 Qwen2.5-0.5B-Instruct、50 条 Prompt、每条最多 100 个新 token。预热后同步计时 5 轮。下面是这 5 轮的均值。

- Transformers 串行：105.95331433220001 秒，0.4719291108695247 QPS，42.69070736925721 token/s
- Transformers batch=8：17.759373081800003 秒，2.8157533823197163 QPS，256.17724272344776 token/s
- vLLM 离线批量：1.2540772117999495 秒，39.93808071950467 QPS，3610.4024970432224 token/s

2026-12-22 的工具参数和正则测量在 `data/runs/20261222/20261222T194033/`。同一批用例分别显式传了 `repetition_penalty=1.1` 和 `1.0`。`guided_json` 的完整 Schema 两次都是 100/100。Schema 通过且语义核对通过的合计，两次都是 85/100。`7 本笔记本，18900001111` 在 `guided_json` 下两次都写成 `18900011111`。

2026-12-18 跑过五个 demo，记录在 `data/runs/20261218/20261218T200748/`。那一次完整 Schema 通过数是裸 Prompt 72/100，`response_format` 73/100，`guided_json` 100/100。`guided_choice`、`guided_json` 示例和 `response_format` 示例仍以这一次打印为准。

2026-06-30 的吞吐在 `data/runs/20260630-20260701/20260630/`，2026-07-01 的工具参数在 `data/runs/20260630-20260701/20260701/`。2026-12-18 的单轮离线吞吐在 `data/runs/20261218/20261218T183338/`。说明见 [2026-06-30 和 2026-07-01 的运行](docs/run-2026-06-30.md)、[2026-12-18 的运行](docs/run-2026-12-18.md)、[2026-12-19 的离线重复测量](docs/run-2026-12-19.md) 和 [2026-12-22 的工具参数语义测量](docs/run-2026-12-22.md)。还没做的方向见 [docs/NEXT.md](docs/NEXT.md)。

## 运行测试

骨架测试不加载模型。在仓库根目录执行：

```bash
export PYTHONPATH=src
python -m unittest discover -s tests
```

设计决策见 [docs/DECISIONS.md](docs/DECISIONS.md)。
