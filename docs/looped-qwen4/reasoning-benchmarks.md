# Experimental Looped-Qwen4 reasoning benchmarks

This pilot compared T=1, T=2 and T=3 on 153 identical tasks per depth, for 459 scored task attempts. T=3 passed more LiveCodeBench tasks in this sample. The uncertainty interval includes zero. T=1 delivered the most successful tasks per inference hour in every suite.

## Setup

All depths used Qwen4-35B-A3B UD-Q4_K_M with Q8_0 KV on a Windows workstation with an RTX 4070 Ti 12 GB. The RustingStrata build was `56176f45`, with six CPU threads, one slot, a 131,072-token context capacity, a prefill chunk size of 4,096 and MTP disabled. Each depth ran alone on the GPU. T=1 used the stock path. T=2 and T=3 used the pinned Sushi adapters for their respective depths. Generation was greedy with the same request and output budget within each suite. The published manifest records the selected IDs, pinned revisions and hashes. [Run manifest](results/reasoning-q8-manifest.json)

| Suite | Selection and scoring |
| --- | --- |
| MATH-500 | 30 tasks, six per difficulty level. Math-Verify compared the final boxed answer with the reference. Output cap of 2,048 tokens. |
| MuSR | 30 tasks, ten per category. Scored the final answer letter. Output cap of 1,024 tokens. |
| LiveCodeBench | 15 medium and 15 hard tasks from the January–April 2025 data shard. The pinned evaluator ran public and private tests in an isolated container. Output cap of 4,096 tokens. |
| BFCL Multi-Turn Base | 15 selected cases, evaluated with the official scorer using the RustingStrata OpenAI-compatible API. Output cap of 1,024 tokens per call. |
| RULER | 48 cases, eight each for variable tracking and multi-query retrieval at approximately 32K, 64K and 128K. The multi-query variant uses a synthetic noise haystack. A task passed when the response contained every expected value. Output cap of 128 tokens. |

## First-attempt accuracy

| Suite | T=1 | T=2 | T=3 |
| --- | ---: | ---: | ---: |
| MATH-500 | 28/30 | 28/30 | 28/30 |
| MuSR | 18/30 | 19/30 | 20/30 |
| LiveCodeBench | 6/30 | 5/30 | 9/30 |
| BFCL Multi-Turn Base | 8/15 | 8/15 | 9/15 |
| RULER | 48/48 | 48/48 | 48/48 |

Each comparison below counts gains and losses on the same items, followed by the change in accuracy and a paired 95% task-bootstrap interval in percentage points.

| Suite | T=2 vs T=1 | T=3 vs T=1 | T=3 vs T=2 |
| --- | --- | --- | --- |
| MuSR | +4 / −3, +3.3 [−13.3, +20.0] | +3 / −1, +6.7 [−6.7, +20.0] | +3 / −2, +3.3 [−10.0, +16.7] |
| LiveCodeBench | +2 / −3, −3.3 [−16.7, +10.0] | +5 / −2, +10.0 [−6.7, +26.7] | +5 / −1, +13.3 [0.0, +30.0] |
| BFCL Multi-Turn Base | 0 / 0, 0.0 [0.0, 0.0] | +2 / −1, +6.7 [−13.3, +26.7] | +2 / −1, +6.7 [−13.3, +26.7] |

All depths passed the same 28 math tasks and all RULER tasks. The RULER selection reached the accuracy ceiling at all three lengths. The observed ties apply to this sample. On the 15 hard LiveCodeBench tasks, the counts were 0, 1 and 3 at T=1, T=2 and T=3 respectively. [Per-group and paired results](results/reasoning-q8-t1-t2-t3.json)

## Speed and output budgets

| Suite | Inference minutes, T=1 / T=2 / T=3 | Successes per inference hour, T=1 / T=2 / T=3 | Responses ending at the token cap, T=1 / T=2 / T=3 |
| --- | ---: | ---: | ---: |
| MATH-500 | 4.4 / 5.0 / 5.6 | 382.9 / 334.6 / 298.7 | 1 / 0 / 0 |
| MuSR | 3.6 / 4.7 / 7.4 | 300.4 / 243.6 / 161.5 | 1 / 0 / 0 |
| LiveCodeBench | 8.4 / 12.2 / 13.1 | 42.7 / 24.7 / 41.3 | 4 / 5 / 2 |
| BFCL Multi-Turn Base | 4.7 / 6.1 / 8.0 | 102.3 / 78.6 / 67.4 | — |
| RULER | 38.1 / 52.5 / 73.9 | 75.6 / 54.9 / 39.0 | 8 / 11 / 13 |

Single-response suites use elapsed request time, including prefill and decode. BFCL uses the sum of model call latencies within each case. At 128K, median RULER response times across the 16 matched requests were 87.6, 120.6 and 178.3 seconds. A response could receive RULER credit at the cap if it already contained all expected values.

The small selections, one greedy attempt per item and specific hardware and quantization limit generalization. The BFCL result measures these short multi-turn scenarios. The separate 128K stability run still recorded missed repeat tool calls. [Known limitations](known-limitations.md) · [Earlier speed runs](benchmarks.md)
