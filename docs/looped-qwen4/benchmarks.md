# CUDA benchmark measurements

## Upstream T=1 control

The RTX 4070 Ti completed all five input lengths with F16 KV, six CPU threads,
131,072 context slots and MTP disabled. The engine reported 2,560 MiB of KV
and 2,168 GPU-resident experts out of 10,240. The workload uses the engine's
deterministic repeated prose. Each row excludes the warm-up.

| Input tokens | Measured runs | Median prefill tok/s | Median decode tok/s | Decode min–max |
|---:|---:|---:|---:|---:|
| 1,024 | 5 | 1,407.3 | 91.3 | 91.0–92.4 |
| 4,096 | 5 | 2,433.2 | 91.7 | 91.1–92.0 |
| 32,768 | 3 | 2,163.2 | 86.5 | 84.8–86.5 |
| 65,536 | 3 | 1,907.5 | 85.6 | 85.5–85.7 |
| 130,944 | 3 | 1,585.0 | 81.2 | 80.1–81.2 |

Per-process dedicated memory reached 10.55 GiB. WDDM reported 22.17 GiB of
shared memory during model load and a median of 174 MiB over the sampled run.
The engine process reached a lifetime peak working set of 23.47 GiB.
The median GPU utilization across samples was 86.5%. One machine-wide paging
sample recorded pages leaving memory. [Summary, sample distributions and artifact digests](results/upstream-t1.json)

The clean upstream baseline is commit `90be912bfd76ed0a8ac62f86e9b8beebeabbc82b`.
It was built from a Git archive with `cargo build --release --locked`, Rust
1.100.0, MSVC 2022, and the repository's native CPU target configuration. The
resulting Windows executable has SHA-256
`7691bf112ec3594a6fce252cede5359a00aaaa86ecd2726c47860429c7dc78b3`.
The model shards on this machine have SHA-256 values
`e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` and
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.
Both match the LFS hashes published at revision
`85a51187d937d87d799be9a10fa30732ee31432c` in
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M).

`tools/looped_qwen4/baseline.ps1` provides an initial synthetic throughput run.
It uses CUDA, F16 KV, 131072 context, six threads, disabled MTP, and 128
requested output tokens. It performs one warm-up per prompt length followed by
five short or three long repetitions. Its input is the engine's repeated prose,
so the results cannot establish coding quality or represent the agentic
workloads in the specification. The script's raw engine output and summary
must be retained with the benchmark environment and validated before reporting
results. Each arm starts with an empty, run-specific XDG_CACHE_HOME. Learned expert
placement and JIT caches stay under that arm's output directory. The built-in
decoder can terminate at EOS. It computes its rate from the actual number of
emitted tokens, but strata.bench.v1 records only the requested length. This
test alone cannot establish 128 sustained decode steps. A separate run must
capture the API usage counters, TTFT and peak resource measurements.

The following PowerShell commands run each mode after setting the paths and
revisions to the actual files and build being compared. The two `ModelShards`
paths identify the second model shard and the first shard is supplied as
`Model`. Provide the relevant adapter repository revision for each loop mode.
Use a fresh output directory for each run. The loop-mode commands require a
build that actually implements the corresponding CLI options.

```powershell
$engine = 'C:\path\to\rustingstrata.exe'
$model = 'C:\path\to\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
$second = 'C:\path\to\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'
$common = @{ Engine=$engine; Model=$model; ModelShards=@($second); Output='C:\path\to\results'; EngineRevision='<commit>'; BuildConfiguration='cargo build --release --locked'; ModelRevision='85a51187d937d87d799be9a10fa30732ee31432c' }
./tools/looped_qwen4/baseline.ps1 @common -LoopDepth 1
./tools/looped_qwen4/baseline.ps1 @common -LoopDepth 2 -LoopAdapter 'C:\path\to\sushi\default_t2' -AdapterRevision '<adapter-commit>'
./tools/looped_qwen4/baseline.ps1 @common -LoopDepth 3 -LoopAdapter 'C:\path\to\sushi\default_t3' -AdapterRevision '<adapter-commit>'
```

Set `STRATA_NVRTC` and `PATH` to the installed CUDA NVRTC runtime when it is
not discoverable by the engine. The harness does not stop or restart a server.

To publish a completed run, use `python tools/looped_qwen4/publish_benchmark.py RUN_DIRECTORY OUTPUT.json`. The report retains artifact filenames and checksums, the individual rates and sample standard deviations. Its hashes identify the original engine JSON, console log and PowerShell summary.

For the separate eight-bit cache experiment, pass `-Kv q8` and choose a fresh results directory. CUDA uses GGML Q8_0 storage (32 signed bytes plus a two-byte scale per 32 elements). At 131072 positions the theoretical KV payload is 1.328125 GiB for T=1, 1.859375 GiB for T=2 and 2.390625 GiB for T=3. This accounting excludes QSA, recurrent states, allocator overhead and expert weights. Record measured memory and output divergence separately for each precision. F16 is the primary acceptance configuration.

The API servers also recorded KV and prefill allocations and GPU expert counts at startup for each depth and cache format. [API startup allocations and run settings](results/api-startup-placement.json)

For Windows process telemetry, start this sampler in a second PowerShell
session once the benchmark engine starts. Identify the process by its full
executable path and command line. It exits when that process exits.

```powershell
./tools/looped_qwen4/sample_process.ps1 -EnginePid $enginePid -Output D:/eval/t1-process.jsonl
```

The sampler records per-process WDDM dedicated/shared memory, working set,
lifetime peak working set, private memory and CPU usage in core equivalents.
It also records machine-wide committed bytes and paging I/O. Unavailable PDH
counters are null with their error details. Periodic maxima can miss short
peaks. Pages read from disk can include file-backed accesses.

After the server exits, summarize that process using its run configuration.
Use a separate output file per process, including any repeat run. The scope
argument records which workloads ran during the sampling interval.

```powershell
python tools/looped_qwen4/summarize_process.py D:/eval/t1-process.jsonl D:/eval/T1.json D:/eval/t1-memory.json --scope "Server startup and F16 API evaluation"
```

Each counter reports the number of available observations. CPU usage is
process CPU time divided by elapsed time, in logical core equivalents.
The median covers the sampled lifetime, including gaps between requests.


## Streamed coding, review and tool workloads

The streaming driver calibrates novel synthetic repository prompts with the
server's count endpoint. By default it measures 1,024 and 130,944 input tokens
with a 128-token output budget. Each trial issues a new request and repeats
its exact payload. Label a request as a cache hit only when reported cache-read
tokens support that claim. The warm-up pair is excluded. Each short workload
has five measured pairs and each long workload has three.

First-visible latency measures the time until text or a tool call becomes
visible to the client. A tool call may be buffered. The client observes the
post-prefill Messages start event and the final stop event, and computes
decode throughput from the reported output tokens over that interval. Record
the number of runs actually producing 128 tokens before making a sustained
128-token decode claim.

```powershell
python tools/looped_qwen4/stream_bench.py prepare --url http://127.0.0.1:8190 --model qwen4-35b-a3b --cases D:/eval/stream-cases.json
python tools/looped_qwen4/stream_bench.py run --url http://127.0.0.1:8190 --config D:/eval/T1.json --cases D:/eval/stream-cases.json --output D:/eval/t1-stream.jsonl
python tools/looped_qwen4/stream_bench.py summary --cases D:/eval/stream-cases.json --records D:/eval/t1-stream.jsonl --output D:/eval/t1-stream-summary.json
```

Use the same case file and change only the model instance, provenance file
and output location for each arm. Supply the coding-collector provenance
fields plus `kv`, `threads`, `mtp` and `ctx`. Keep raw row records outside
version control. Responses include public synthetic outputs only.

## Adapter timing

The ignored `gpu_model::loop_ops::tests::profile_adapter_operations` release
test measures a complete extra pass's adapter operations at 1, 32 and 4,096
token rows. At decode width it also measures the entry and each mixer
independently. All inputs, scratch and weights are on the GPU before timing.
Each group warms up and records five repetitions. A CUDA event pair times
work on the stream. Host clocks separately measure submission time and time
through synchronization. These intervals can overlap. Each reported value
is in microseconds per group invocation, with the inner iteration count
recorded. Device synchronization and restoring the in-place input take place
between measurement blocks.

```powershell
$env:STRATA_TEST_LOOP_ADAPTER = 'D:/adapters/sushi/default_t3'
$env:STRATA_TEST_LOOP_PROFILE = 'D:/eval/t3-adapter-profile.json'
cargo test --release --locked --lib gpu_model::loop_ops::tests::profile_adapter_operations -- --ignored --exact
```

This microbenchmark runs the adapter without transformer weights or expert
offload traffic. Its timings characterize isolated adapter and launch cost.
End-to-end latency requires the full-model measurements above.

## F16 throughput across loop depths

Each cell gives median prefill / decode in tokens per second on the same repeated-prose workload. All four runs used a 131,072-token F16 cache and the same model shards.

| Input tokens | Upstream T=1 | Candidate T=1 | T=2 | T=3 |
|---:|---:|---:|---:|---:|
| 1,024 | 1,407.3 / 91.3 | 1,396.0 / 91.4 | 916.9 / 64.4 | 675.5 / 46.6 |
| 4,096 | 2,433.2 / 91.7 | 2,470.1 / 91.5 | 1,650.2 / 64.9 | 1,210.8 / 47.2 |
| 32,768 | 2,163.2 / 86.5 | 2,184.8 / 86.4 | 1,470.4 / 59.5 | 1,125.1 / 44.1 |
| 65,536 | 1,907.5 / 85.6 | 1,926.7 / 85.4 | 1,306.5 / 58.8 | 992.3 / 43.2 |
| 130,944 | 1,585.0 / 81.2 | 1,596.2 / 80.9 | 1,091.1 / 55.1 | 839.9 / 40.6 |

At 130,944 input tokens the candidate T=1 decode median was 0.37% below upstream. T=2 and T=3 exceeded their respective 35 and 25 tok/s minimum targets on this workload. See the distributions and build metadata for each run. [upstream-t1](results/upstream-t1.json) [candidate-f16-t1](results/candidate-f16-t1.json) [candidate-f16-t2](results/candidate-f16-t2.json) [candidate-f16-t3](results/candidate-f16-t3.json)

## F16 cache and expert placement by depth

The same candidate executable (`9d3263de`) reported the following GPU
allocations at startup on the RTX 4070 Ti with 131,072 context slots.
All three runs used F16 KV and a 4,096-token prefill chunk.

| Depth and run record | KV (MiB) | Prefill (MiB) | GPU-resident experts out of 10,240 | GPU expert weights (MiB) |
| --- | ---: | ---: | ---: | ---: |
| [T=1](results/candidate-f16-t1.json) | 2,560 | 1,166 | 2,168 | 4,068 |
| [T=2](results/candidate-f16-t2.json) | 3,584 | 1,166 | 1,421 | 2,667 |
| [T=3](results/candidate-f16-t3.json) | 4,608 | 1,166 | 829 | 1,555 |

Each additional core pass required 1,024 MiB more KV storage at this
context. End-to-end timings include both the extra core execution and
changes in expert placement.

## T=3 cache precision and expert placement

On the RTX 4070 Ti, the same T=3 executable and compact adapter reported the
following allocations at startup with 131,072 context slots, a 4,096-token
prefill chunk and a 512 MiB VRAM margin.

| KV format | KV allocation (MiB) | Prefill allocation (MiB) | GPU-resident experts out of 10,240 | GPU expert weights (MiB) |
|---|---:|---:|---:|---:|
| F16 | 4,608 | 1,166 | 829 | 1,555 |
| Q8 | 2,448 | 1,166 | 1,979 | 3,713 |

Q8 saved 2,160 MiB of KV storage. The automatic placement policy used the
available capacity for 1,150 additional experts. Full-model timing therefore
includes changes in expert placement as well as the cost of reading the cache.

At 130,944 input tokens the Q8 medians were 880.0 tokens/s for prefill and
48.6 tokens/s for decode (48.5–48.9 across three runs). Relative to the same
T=3 build with F16 KV, prefill increased by 4.8% and decode by 19.7%.
[Q8 measurements, telemetry and raw artifact hashes](results/candidate-q8-t3.json)

## Streaming code generation at 128K

Each measured pair used a new 130,944-token coding prompt followed by an
immediate repeat. All 18 responses generated 128 tokens. Times in seconds
are medians of three measured pairs per depth after warm-up, using F16 KV,
the RTX 4070 Ti and engine revision `56176f45c17c2e71fbbe645d1571e73356de9809`.
The first-visible metric starts at request submission and ends when visible
content arrives at the client.

| Depth | New, first visible | New, complete | Repeat, first visible | Repeat, complete |
| --- | ---: | ---: | ---: | ---: |
| T=1 | 94.704 | 96.313 | 0.375 | 2.000 |
| T=2 | 133.438 | 136.094 | 0.359 | 2.734 |
| T=3 | 173.015 | 176.422 | 0.406 | 3.734 |

The server reported 13 cached tokens and 130,931 newly processed tokens for
every measured new prompt. Each repeat reused 130,939 tokens and processed
five. These counts matched across depths for every pair. The new-request
column therefore includes a small shared prefix.

The client also retained the output text. At each depth, none of the five
measured 1,024-token coding pairs or three 130,944-token coding pairs
produced identical text on immediate repeat, despite identical request
bodies and temperature zero. This includes stock T=1 in the candidate
binary. The benchmark establishes the latency of prefix reuse. Identifying
the cause of output divergence would require comparing logits from the
same prefix with and without reuse under controlled execution settings.

All 24 code-review pairs also produced different visible text. Across the
combined 48 F16 coding and review pairs, six differed at the first visible
character (one T=1, four T=2 and one T=3). The other 42 shared some text
before diverging. This counts Unicode characters in the assembled stream.
Token IDs and logits were not recorded by the streaming client. A comparison
of the first generated token alone would miss differences that start later.

### Short streamed requests with T=3 and Q8_0 KV

Each cell gives the median across five measured 1,024-token requests after
warm-up. Both cache configurations used engine `56176f45`, the compact T=3
bundle and the same request manifest. The repeat immediately followed the
corresponding new request.

| Workload | Phase | First visible event F16 / Q8_0 (s) | Decode F16 / Q8_0 (tokens/s) | End-to-end F16 / Q8_0 (s) |
|---|---|---:|---:|---:|
| Coding | New | 2.109 / 1.875 | 39.2 / 47.9 | 5.344 / 4.531 |
| Coding | Repeat | 0.125 / 0.109 | 40.8 / 49.3 | 3.250 / 2.688 |
| Review | New | 2.125 / 1.922 | 39.8 / 48.5 | 5.313 / 4.547 |
| Review | Repeat | 0.125 / 0.094 | 40.2 / 48.2 | 3.281 / 2.719 |
| Tool | New | 3.063 / 2.625 | 44.1 / 52.2 | 3.078 / 2.625 |
| Tool | Repeat | 1.266 / 1.062 | 44.6 / 53.0 | 1.266 / 1.062 |

Each precision returned the expected tool name and arguments on all ten
measured short tool requests. Expert residency changed with cache precision.

### Streamed T=3 requests at 130,944 input tokens

Each median covers three measured requests after warm-up. The new and
repeat phases share the same request body. Both precisions completed every
request, including all six measured tool calls with the expected arguments.

| Workload | Phase | First visible event F16 / Q8_0 (s) | Decode F16 / Q8_0 (tokens/s) | End-to-end F16 / Q8_0 (s) |
|---|---|---:|---:|---:|
| Coding | New | 173.015 / 171.844 | 37.2 / 43.1 | 176.422 / 174.781 |
| Coding | Repeat | 0.406 / 0.360 | 38.3 / 42.0 | 3.734 / 3.391 |
| Review | New | 173.797 / 172.625 | 37.6 / 43.6 | 177.172 / 175.578 |
| Review | Repeat | 0.406 / 0.375 | 37.4 / 44.3 | 3.797 / 3.250 |
| Tool | New | 174.703 / 172.000 | 39.4 / 45.8 | 174.703 / 172.000 |
| Tool | Repeat | 1.718 / 1.469 | 39.5 / 46.5 | 1.718 / 1.469 |

Prefill dominated end-to-end latency on new long inputs. For coding,
the median gain in generation speed with Q8_0 was 15.8%, while median
end-to-end latency fell by 0.9%. [F16 samples and variability](results/stream-t3-f16.json) · [Q8_0 samples and variability](results/stream-t3-q8.json)

### T=1 repeat on the engine used for API evaluation

Engine `56176f45` completed the five-length native benchmark with the
same GGUF shard hashes, build settings, cache precision, thread count
and MTP setting as upstream `90be912b`. At 130,944 input tokens its median
prefill was 1,624.4 tokens/s and its three decode rates were 83.8, 83.9
and 84.0 tokens/s. Upstream medians were 1,585.0 and 81.2 respectively.
No measured length exceeded the 2% T=1 regression threshold in this run.
The runs occurred at different times, so the higher repeat throughput does
not establish a speedup caused by the feature. [Repeat results](results/repeat-56176f45-f16-t1.json) · [Upstream results](results/upstream-t1.json)

On the same build with the compact T=2 adapter, median prefill at 130,944
input tokens was 1,119.9 tokens/s and median decode was 57.0 tokens/s
(57.0–57.3 across three measured runs). T=2 retained 68% of T=1 decode
throughput and exceeded the 35 tokens/s minimum target on this synthetic
workload. The F16 KV allocation grew from 2,560 to 3,584 MiB, reducing the
GPU-resident expert count from 2,168 to 1,421. [T=2 repeat results](results/repeat-56176f45-f16-t2.json)

Across all five context lengths, the engine reported an expert-cache hit
rate of 88.9% for T=1 (108,869 misses and 3,978 swaps) and 80.1% for T=2
(274,481 misses and 4,139 swaps). Its reported expert traffic per token
rose from 600.5 to 832.5 MB. These are engine statistics over the full
run, including warm-ups. Hardware PCIe traffic was not sampled.

### F16 repeat comparison at 130,944 input tokens

| Native benchmark | Median prefill (tokens/s) | Median decode (tokens/s) | KV allocation (MiB) |
|---|---:|---:|---:|
| Upstream T=1 | 1,585.0 | 81.2 | 2,560 |
| Candidate T=1 | 1,624.4 | 83.9 | 2,560 |
| Candidate T=2 | 1,119.9 | 57.0 | 3,584 |
| Candidate T=3 | 832.7 | 40.5 | 4,608 |

All three candidate runs used engine `56176f45`. The three measured T=3
decode rates were 40.5, 40.5 and 40.7 tokens/s. Over its five-length run
T=3 reported a 66.1% expert hit rate, 599,938 misses and 3,363 swaps.
Both loop depths exceeded their desired synthetic decode rates. The
separate coding evaluation missed its T=3 quality target. [T=3 repeat results](results/repeat-56176f45-f16-t3.json) · [Coding quality](quality-evaluation.md)

## Paired T=1 and T=2 with Q8_0 KV

Both modes ran on the same RTX 4070 Ti with UD-Q4_K_M, engine `56176f45`, six CPU threads, 131072 context positions and MTP disabled. The table gives medians for new streaming code-generation requests after warm-up (five short and three long samples). The long requests reused 13 prefix tokens.

| Metric | T=1 | T=2 |
| --- | ---: | ---: |
| Decode at 1024 input tokens, tokens/s | 81.9 | 62.5 |
| Decode at 130944 input tokens, tokens/s | 78.0 | 54.3 |
| Prefill at 130944 input tokens, tokens/s | 1321.9 | 957.9 |
| First visible event at 130944 input tokens, seconds | 99.2 | 136.8 |
| Allocated KV cache, MiB | 1360 | 1904 |
| HumanEval+ first-attempt successes | 137/164 | 139/164 |
| Successful HumanEval+ tasks per inference hour | 967 | 730 |

T=2 gained seven solutions and lost five relative to T=1. Its paired Pass@1 difference was +1.22 percentage points (95% task-bootstrap interval -3.05 to +5.49). T=1 delivered more passing solutions per hour. Both modes passed all eight measured new streaming tool requests. These workloads measure Python coding and a specific tool schema. The separate T=3 stability failures remain open.

Use the collection and official grading commands in [quality evaluation](quality-evaluation.md) with Q8 cache settings for both modes, then run `python tools/looped_qwen4/paired_eval.py report --directory <scored-directory> --t1-t2-only`. [Per-workload results, scorer hashes and machine configuration](results/q8-t1-t2.json)
