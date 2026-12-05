# Baseline benchmark status

No performance measurements have been collected for the feature or the pinned
upstream baseline. The RTX 4070 Ti is occupied by an existing Qwen4 server.
An automatic approval review rejected the attempted command to stop that
server, even though the owner had authorized stopping and restoring it. The
review returned `blocked by policy` without a more specific reason. The server
remains healthy. If its owner stops it manually for this run, the lab will
restore it afterwards.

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

The benchmark has not been run or validated against a real GPU result. T=2 and
T=3 measurements, memory breakdowns, quality results, and the two-hour
reliability test remain outstanding.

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
