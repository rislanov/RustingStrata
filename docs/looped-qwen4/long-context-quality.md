# Long-context quality

The corpus has 20 synthetic repository cases at each combined context limit of 32,768, 65,536 and 131,072 tokens. Each set contains four cases each of direct lookup, dependency tracing, arithmetic over cross-file data, selection of a retired release under an explicit instruction, and a tool call with four typed arguments. Relevant records appear near 3%, 31%, 67% and 95% of the distractor records in a seeded order. A task has the same answer at all three lengths. No private repository data is used.

Prepare the case manifest once against an isolated T=1 server running the actual GGUF. Use the same model alias for every mode. The preparation step uses the engine's Anthropic count endpoint, including its chat template and tools, to leave 128 output slots and at most three additional unused slots. This is a generator-level count with an independent runtime check against the generation response. Every arm checks the SHA-256 of each canonical request. Files are created with exclusive access so an existing run cannot be overwritten.

```powershell
python tools/looped_qwen4/context_eval.py prepare --url http://127.0.0.1:8190 --model qwen4-35b-a3b --cases D:/eval/context/cases.json
python tools/looped_qwen4/context_eval.py run --url http://127.0.0.1:8190 --config D:/eval/T1.json --cases D:/eval/context/cases.json --output D:/eval/context/results
```

Repeat `run` with the T=2 and T=3 instance and its provenance file. The config format matches the coding collector, including the GGUF revision and hashes, template hash, adapter identity, engine revision and executable hash. Sampling for these cases is greedy with thinking disabled and a fixed 128-token response limit. Run each mode in a fresh server process with the same settings and case order to measure the same sequence of prefix-cache opportunities.

```powershell
python tools/looped_qwen4/context_eval.py report D:/eval/context/results/T1.jsonl D:/eval/context/results/T2.jsonl D:/eval/context/results/T3.jsonl --output D:/eval/context/paired.json
python -B tools/looped_qwen4/test_context_eval.py
```

For the separate T=3 cache-precision comparison, collect the same cases into a new directory with `kv` set to `q8` in the provenance file and `--kv q8` on the server. Record `kv` as `f16` for the control. The paired report requires the same adapter, executable, hardware and other recorded runtime settings in both arms. Automatic expert placement can still differ between arms as the cache reservation changes, so record the actual placement from each startup log.

The two T=3 servers used the following launch settings. Set the four paths
to the tested executable, first GGUF shard, pinned compact T=3 adapter
directory and a fresh slot directory for this arm. Start one server at a
time. Set the cache argument to `f16` or `q8` to match its provenance file.

```powershell
& $engine serve --model $gguf --alias qwen4-35b-a3b --addr 127.0.0.1:8190 `
    --gpu --backend cuda --ctx 131072 --kv $kv --threads 6 --mtp 0 `
    --chunk 4096 --vram-margin 512 --parallel 1 --arena --prefill-cpu `
    --reasoning-effort none --slot-save-path $slots --loop-adapter $adapter --loop-depth 3
```

During the measured Q8 run, a 57-second CPU build of the cache replay test
overlapped the 32K quality cases. The raw elapsed times include that load,
so the 32K Q8 quality timings cannot establish an isolated speed difference.
Use the dedicated throughput benchmark for that comparison. The build
did not launch the CUDA test or change the evaluation prompts. A second CPU-only check of the revised replay test overlapped prefill for Q8 case `131072/lookup/1` from 04:59:55 to 05:00:55 UTC. The preceding lookup finished at 04:58:29 UTC. Treat elapsed times from that interval as including concurrent compiler load.

```powershell
python tools/looped_qwen4/context_eval.py compare-kv D:/eval/context/results/T3.jsonl D:/eval/context/q8/T3.jsonl --output D:/eval/context/t3-f16-vs-q8.json
```

Scoring requires a valid JSON object with exactly the expected keys and typed values, or a single correctly named tool call with all expected arguments. The harness saves the complete server responses, request hashes, elapsed time and usage. Infrastructure errors count as unsuccessful attempts and are reported separately. Each paired summary includes the sample count, accuracy, difference from the control (T=1 for the depth comparison, F16 for the precision comparison), counts of newly passing and newly failing cases, a task-resampled 95% percentile interval, output tokens, tool calls and successful tasks per hour. With four cases per workload and context, the individual intervals are exploratory. Results at different context lengths share task identities and should be analyzed separately.

Four offline unit tests passed. They exercised calibration at all three target sizes with a deterministic mock counter, oracle grading for each task type, paired reporting and rejection of incomplete results.

## Stock model at 32K

With the pinned UD-Q4_K_M GGUF, F16 KV and the 128-token output budget,
T=1 passed 3 of 20 strict checks. All three successes were tool calls
(3 of 4). All 16 text responses failed whole-response JSON parsing.
Eight returned the correct object inside a Markdown fence. Seven more
began with a fenced object containing the correct value and then added
explanations. One trace response lacked a complete object. All 20
requests received API responses. These diagnostics preserve the strict
score. The paired F16 results for all three depths appear below.

## Stock model at 64K

T=1 passed 4 of 20 strict checks with F16 KV. All four tool calls had the
expected name and arguments. None of the 16 text responses satisfied the
whole-response JSON requirement. Every request accounted for 65,408 input
tokens including prefix hits, with 128 tokens reserved for generation.
Seven text responses reached the output limit and nine ended naturally.
All 20 requests received API responses.

At 64K, T=2 had the same strict outcome as T=1 on each of the 20 paired
cases. Both passed all four tool calls. In the 16 text responses, T=2
started with the expected JSON object in 16/16 cases, compared with 14/16
for T=1, allowing an opening Markdown fence and ignoring trailing text.
The difference came from the multi-hop calculations (4/4 versus 2/4).
This diagnostic does not change the whole-response scores.

## Stock model at 128K

All 20 requests used 130,944 input tokens, including cached tokens. Four
cases were evaluated per workload. The diagnostic column checks the first
JSON object at the start of the text after an optional Markdown opening
fence. It permits trailing explanations and leaves the strict score intact.

| Workload | Strict passes | Correct first object | Reached 128 output tokens |
| --- | ---: | ---: | ---: |
| Value lookup | 0/4 | 4/4 | 0/4 |
| Cross-file dependency | 0/4 | 4/4 | 4/4 |
| Multi-hop calculation | 0/4 | 2/4 | 4/4 |
| Release selection | 0/4 | 4/4 | 0/4 |
| Tool calls | 4/4 | Inapplicable | 0/4 |

All 60 T=1 records across the three contexts matched the complete case
manifest and expected input counts. The raw JSONL SHA-256 is
`7f625f4ca6166ad85be0f78d94d1f3ec4515173a1633b7a46291e8f0a2d25964`.

In the paired 128K cross-file dependency cases, T=2 returned the expected
zone in its opening JSON object on three of four prompts. On seed 3 it
put the intermediate team ID in the zone field. Its trailing explanation
reached the correct zone mapping before the output limit. For the same
seed, T=2 returned the correct zone at 32K and 64K, and T=1 returned it at
all three lengths. This case documents a semantic regression that the
whole-response score alone hides because both responses failed formatting.

## Completed T=2 F16 evaluation

T=2 matched all 60 entries in the same request manifest as T=1, including
the input token counts reported by the server. All requests returned API
responses. Its strict scores were 4/20 at each context. Only one paired
outcome changed: at 32K, T=2 issued the expected tool call for seed 3 in
85 output tokens. T=1 reached its 128-token limit without issuing a call.

| T=2 workload at 128K | Strict passes | Correct first object | Reached 128 output tokens |
| --- | ---: | ---: | ---: |
| Value lookup | 0/4 | 4/4 | 0/4 |
| Cross-file dependency | 0/4 | 3/4 | 2/4 |
| Multi-hop calculation | 0/4 | 2/4 | 4/4 |
| Release selection | 0/4 | 4/4 | 0/4 |
| Tool calls | 4/4 | Inapplicable | 0/4 |

The raw T=2 JSONL SHA-256 is
`439b4f96db655b6aef6a4b286f04e003e2ff900546345f8f01a9a3c703e98ee8`.

### Paired calculation results at 32K with F16 KV

All twelve calculation responses reached the 128-token output limit and failed
the strict grader. The table records the value of `admitted` in the first JSON
object for the separately reported content diagnostic. A dash means the
decoder could not read a complete object at the first opening brace.

| Case seed | Expected | T=1 | T=2 | T=3 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 23 | 23 | — | 77 |
| 1 | 45 | 45 | — | 45 |
| 2 | 24 | 24 | 24 | 24 |
| 3 | 32 | — | 32 | 32 |

T=1 and T=3 each returned three correct values across the four cases. T=3
recovered seed 3 and introduced a wrong numerical value on seed 0.

### Tool calls at 64K with F16 KV

All three depths processed 65,408 input tokens for each of the four rollout
requests, with 128 tokens available for the answer. T=1 and T=2 returned the
required call with correct arguments on all four. T=3 succeeded on seed 1
in 85 tokens. For seeds 0, 2 and 3 it emitted prose tracing the service
configuration, reached the output limit and returned zero tool calls.
The three failures therefore occurred before the client received arguments.
These trials do not establish whether a larger output budget would recover
the calls.

### Cross-file dependency at three context lengths

For dependency seed 3 the requested zone is `701d2262`, and the intermediate
team is `076ae504`. T=1 returned the zone in its first JSON object at all
three lengths. T=2 and T=3 returned the zone at 32K and 64K, then returned
the team as the zone at 128K. Both 128K responses also contained the correct
zone later in the text. An application consuming the first object would
therefore receive the wrong value. The identities are fixed across lengths,
while the number of distractor records changes.

### Completed F16 comparison

All 180 requests returned API responses. Each cell below gives strict
passes out of 20 followed by correct first JSON objects out of 16 text
tasks. All strict passes came from tool calls.

| Context slots | T=1 | T=2 | T=3 |
| ---: | ---: | ---: | ---: |
| 32,768 | 3/20, 15/16 | 4/20, 14/16 | 4/20, 15/16 |
| 65,536 | 4/20, 14/16 | 4/20, 16/16 | 1/20, 13/16 |
| 131,072 | 4/20, 14/16 | 4/20, 13/16 | 4/20, 13/16 |

At 128K, T=3 completed all four tool calls. That result coexists with the
three missed calls at 64K and the failures in the separate multi-turn soak.
The raw T=3 JSONL SHA-256 is
`bd5fe22a9fb4d1debb0a44b0cf1ac1453e5b6ad7c6a05ca5480a4bc56f093eac`.
[Paired results, input identities and run configurations](results/context-f16-all-depths.json)

### T=3 cache precision at 32K

With the same four cross-file tool requests, F16 returned four correct calls
and Q8_0 returned two. On seeds 1 and 3, F16 delivered the call in 85
output tokens. Q8_0 reached the 128-token limit with only text in the
response. Both precisions delivered correct calls in 83 tokens on seeds 0
and 2. Both also returned the correct first JSON object on 15 of 16 text
tasks, although their failed calculation cases differed. Each arm used
automatic expert placement, which changed along with cache precision.

Across these 20 requests, the median server-reported expert hit rate was
48.7% with F16 (range 34.3–51.9%) and 73.0% with Q8_0 (31.5–90.1%).
These are unweighted per-request rates. All 20 requests were consecutive
in each server log. The F16 server had already logged 257 completed
requests when the series began. The Q8_0 server began with this series.
Expert residency and prior routing history both differed, which limits
attribution of the hit-rate difference to KV precision.

### T=3 cache precision at 64K

Q8_0 returned one correctly named tool call with all four expected arguments
on each of the four cross-file requests (83, 85, 83 and 85 output tokens).
F16 passed only seed 1. Its other three responses reached the 128-token
limit without a tool call. The four-case result changes direction from
32K, where F16 passed four and Q8_0 passed two.

For the 16 text cases, neither precision passed strict whole-response JSON
grading. The first JSON object had the expected value on 13 cases with
F16 and 14 with Q8_0. Three cases changed on that diagnostic: Q8_0 gained
trace seed 3 and instruction seed 3 and lost instruction seed 1.

### T=3 cache precision at 128K

Both precisions passed the four tool cases. All 16 text cases at each
precision failed strict JSON grading. The expected value appeared in the
first JSON object in 13/16 F16 responses and 15/16 Q8_0 responses.
Across the three context lengths, strict totals were 9/60 for F16 and
10/60 for Q8_0. All 120 requests returned without an infrastructure error.
Four seeds per workload give limited evidence about the effect of KV
precision on other prompts. [Per-workload counts, paired intervals and run configurations](results/context-t3-f16-vs-q8.json)

During the 60-request quality series at each precision, sampled peak process
working set was 26.815 GiB for F16 and 26.841 GiB for Q8_0. Peak dedicated
GPU memory attributed to the process was 10.715 GiB in both series. The
engine used the smaller Q8_0 KV allocation to retain additional experts.
All 2,598 F16 and 2,523 Q8_0 Windows counter samples in the evaluation
windows reported zero pages out per second. The windows exclude startup
and the subsequent streaming benchmark. [Sample windows, counter coverage and configurations](results/context-t3-memory.json)

From the repository root, set `$arm` to the directory containing the raw
API runs. The timestamps in the report also work on copies of the logs
with different file creation times.

```powershell
$windows = Get-Content docs/looped-qwen4/results/context-t3-memory.json -Raw | ConvertFrom-Json -AsHashtable -DateKind String
foreach ($kv in 'f16','q8') {
    $w = $windows[$kv]
    python tools/looped_qwen4/summarize_process.py "$arm/api-t3-$kv/process-counters.jsonl" "$arm/t3-$kv.json" "context-memory-$kv.json" --scope $w.scope --window $w.window_start_utc $w.window_end_utc
}
```

This example uses PowerShell 7.5 or newer to preserve the timestamp strings.
