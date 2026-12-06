# Draft upstream PR

**Title** Add experimental native Looped-Qwen4-35B-A3B v4 inference on CUDA

This change adds fixed-depth T=2/T=3 inference on the original GGUF with a revision-pinned local adapter. Physical layers share weight allocations. Recurrent visits have separate attention, GDN, convolution, QSA and CPU mailbox state. The default model path stays at T=1.

The native loader verifies the manifest and sidecar content before uploading adapter weights. Both compact and full exports implement v4 delta RMS matching. Loop mode requires a single CUDA device and one slot, and rejects speculative decoding and persistent session files.

Review the [design](design.md) for the schedule and memory accounting, [implementation notes](implementation.md) for reproduction, and [correctness](correctness.md) for the tested operator tolerances. The [benchmark record](benchmarks.md) and [quality evaluation](quality-evaluation.md) distinguish executed runs from outstanding work.

On a Windows RTX 4070 Ti with 12 GB of VRAM, all three depths completed the synthetic 130,944-token prefill with F16 KV, six CPU threads and MTP disabled. Across three measured runs, median decode rates were 81.2 tokens/s for upstream T=1, 80.9 for candidate T=1, 55.1 for T=2 and 40.6 for T=3. The bench output does not record how many tokens were emitted before EOS. [Measurements and run metadata](benchmarks.md)

The repeat on engine `56176f45`, which also served the quality evaluations, measured 83.9, 57.0 and 40.5 tokens/s at T=1, T=2 and T=3 respectively. A separate 262,016-token input trial with Q8_0 KV at T=3 reached 629.3 tokens/s prefill and 33.8 tokens/s decode. [Same-build comparison](benchmarks.md) · [256K trial](results/extended-56176f45-q8-t3-256k.json)

At 131,072 context positions and T=3, Q8_0 KV reduced cache allocation from 4,608 to 2,448 MiB and raised median synthetic decode throughput from 40.6 to 48.6 tokens/s. On the 20 paired 128K quality cases, both precisions passed the four tool cases and missed the whole-response JSON requirement on all 16 text cases. The first JSON object contained the expected answer in 13/16 F16 and 15/16 Q8_0 responses. [Benchmark record](benchmarks.md) · [Paired quality results](results/context-t3-f16-vs-q8.json)

On 164 HumanEval+ tasks with the same four-bit weights and F16 KV, T=1 solved 142, T=2 solved 140 and T=3 solved 141. T=3 missed the five-point gain target. Its paired difference from T=1 was −0.61 percentage points (95% task-bootstrap interval −3.66 to +2.44). First attempts produced 976, 691 and 488 successful tasks per inference hour respectively. [Official paired evaluation](results/humaneval-all-depths.json)

Across 20 agentic coding tasks, T=1 solved 18 on the first attempt in 112 seconds. T=2 and T=3 solved the same 19 in 178 and 245 seconds respectively. One of the two T=1 failures was a request error. T=2 and T=3 recorded zero request errors. T=1 with retries solved 19 in 133 seconds when time could be shared across tasks. With each task limited to its measured T=3 latency, the T=1 retry replay solved 18. [Paired scores and retry methodology](quality-evaluation.md)

On HumanEval+, replaying T=1 attempts under each task's T=3 deadline matched T=3's 141 successes in 617 seconds of inference, compared with 1,040 seconds for T=3. Pooling time across tasks yielded 145 successes in 700 seconds. Both replay policies assume immediate grading feedback and exclude grading time. [Coding retry budgets](results/humaneval-all-depths.json)

A separate matched 128K cycle at each depth reproduced the T=3 tool-call failure with generated conversation history. All three depths produced the expected call with fixed history and passed four client-isolation probes each. T=1 missed the recall marker. Each depth ran only one matched cycle, so this comparison cannot establish the failure rate or its cause. [Per-depth checks and run configuration](results/matched-tool-cycle.json)

Immediate prefix reuse changed the visible text in all 24 paired greedy coding requests and all 24 paired code reviews across T=1, T=2 and T=3 with F16 KV. Each depth contributed five measured pairs at 1K and three at 128K per workload. The same behavior at T=1 leaves attribution to loop inference unresolved. [Streaming benchmark](benchmarks.md)

At all three depths, the controlled CUDA replay matched every vocabulary logit after reusing a 1,019-token prefix and through four forced decode steps. At T=3 with F16 KV, reusing a 130,654-token synthetic prefix also reproduced every cold-run logit after the 99-token suffix and one forced decode step. In the 128K T=3 Q8_0 session test, both generated-history and fixed-history requests missed the expected tool call. [Controlled replay](correctness.md) · [Q8_0 session result](results/matched-tool-cycle-q8.json)

**Review status** Hold submission. The 127-minute T=3 F16 run completed 21 cycles with successful prefix reuse, streaming cancellation and resets. It missed the expected repeated tool call in 14 cycles and the recall marker in two. One of five long generations ended below the required length. These failures leave the reliability gate open. In the separate 64K cross-file tool workload T=3 passed one of four cases, compared with four for both T=1 and T=2. All depths passed the four tool cases at 128K. A 39-token full-model BF16 comparison matched the CUDA greedy token at all depths and the ordered top five at T=2 and T=3. [BF16 comparison](results/bf16-cuda-39.json) [Long-context results](long-context-quality.md) [Stability results](results/stability-t3-f16.json) · [Known limitations](known-limitations.md)
