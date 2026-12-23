# 2026-12-23 的流式延迟测量

这次只测已经启动的 vLLM OpenAI 服务上的流式 chat 请求。离线吞吐、五个 demo 和当天早些时候的非流式 HTTP 并发没有重跑。当天早些时候的 HTTP 并发见 [2026-12-23 的 HTTP 并发测量](run-2026-12-23-http.md)。并发大于 1 的流式请求没有测。

客户端复用离线吞吐的 50 条 Prompt。`temperature` 是 0，`max_tokens` 是 100，`repetition_penalty` 由客户端显式传 1.0。请求带 `stream=True` 和 `stream_options.include_usage=True`。先预热 4 条请求，预热不计入后面的墙钟。然后按并发 1 串行跑 5 轮。每一轮发完这 50 条。墙钟用 `time.perf_counter()`。

命令在仓库根目录。先启动服务，再跑测量：

```bash
source ~/vllm_env/bin/activate
export VLLM_LAB_MODEL=/path/to/Qwen2.5-0.5B-Instruct
export PYTHONPATH=src
bash src/vllm_lab/start_server.sh
python -m vllm_lab.bench_stream
```

`ttft` 是发出请求到第一个非空 content delta 的时间。`e2e` 是发出请求到流结束的时间。`tpot` 是 `(e2e - ttft) / (completion_tokens - 1)`。`completion_tokens` 取自流结束时的 `usage`。`content_chunks` 只记录非空 content 块的个数，不代替 token 数。分位数用线性插值，位置是 `(n-1)*p`。`qps` 是该轮成功请求数除以该轮墙钟。`qps_mean` 是 5 轮 `qps` 的均值，不是 `50 / time_mean`。

## 结果放在哪

这次结果在 `data/runs/20261223/20261223T204042/`。

| 文件 | SHA-256 |
| --- | --- |
| `http_stream_results.json` | `da57509a31a0d1db01ff2e02747c157e320f6f3558022f16cbc7e26ed7d7cb4e` |
| `sampling_params_lines.txt` | `77718363c57c0c5bcf119ecec3fcb69b154a867c5589db0f418f0b892619ac18` |
| `sampling_params_example.txt` | `11946604f32017aeb4ab25b63ee4e31717913c639b3fd1eb12ef869af5fa2880` |
| `http_sampling.txt` | `34d1c35403181911356155242de8b3f128228ca6ee5d89abd91588f8d8f2a457` |
| `server_startup.txt` | `6c0484a527b46631b0563d5875b2158110eca0776bc15a8a459dfa41a85d91da` |

JSON 里保存了每一轮、每一条请求的完整输出、`ttft`、`e2e` 和 `tpot`。

## 5 轮结果

每一轮都是 50/50 成功，错误数是 0。每一轮生成 token 都是 4541。

| 指标 | 5 轮均值 | 样本标准差 |
| --- | --- | --- |
| time | 58.16948478739998 | 2.4478285284807164 |
| qps | 0.8607720503789005 | 0.036096384448350956 |
| tps | 78.17531761541174 | 3.278273635599236 |
| ttft_mean | 0.020456568731994595 | 0.0007275715702259547 |
| ttft_p95_mean | 0.028969676369989646 | 0.005323580846657693 |
| e2e_mean | 1.1633766761399948 | 0.048955417042823496 |
| e2e_p95_mean | 1.5305836743799828 | 0.20024784020740014 |
| tpot_mean | 0.012734159372228136 | 0.0005534299341316033 |

各轮墙钟时间：

- 55.332625297999925，60.98139188399989，57.596601305000036，60.405664373000036，56.53114107700003

这是并发 1 的流式测量。当天早些时候的 HTTP 并发走的是非流式请求，条件不同，数字并列。说明见 [2026-12-23 的 HTTP 并发测量](run-2026-12-23-http.md)。

## HTTP 请求上的采样参数

`sampling_params_lines.txt` 有 254 行。其中 4 行是预热，250 行是后面的计时请求。每一行都是 `temperature=0.0`、`repetition_penalty=1.0`、`max_tokens=100`。

服务启动时，模型的 Hugging Face 生成配置覆盖了默认采样，记录值仍是 `repetition_penalty` 1.1、`temperature` 0.7、`top_k` 20、`top_p` 0.8。这次客户端显式传入的 `repetition_penalty=1.0` 和 `temperature=0.0` 出现在请求日志里。

`server_startup.txt` 还记下：`enable_prefix_caching=True`，`max_num_batched_tokens=2048`，KV cache 7.24 GiB、632,800 tokens、`num_gpu_blocks` 39550、最大并发 308.98x。

## 环境

Python 3.10.12，torch 2.7.0+cu126，vLLM 0.9.2，transformers 4.52.4，CUDA 12.6。GPU 是 NVIDIA GeForce RTX 3080 Laptop GPU，16384 MiB，驱动 610.74。

## 还没做

更大模型、量化和网关见 [NEXT.md](NEXT.md)。并发大于 1 的流式请求这次没有测。
