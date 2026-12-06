# Coding quality evaluation

On the same 164 prompts, T=1 and T=2 each passed 152 HumanEval tasks.
On HumanEval+, T=1 passed 142 and T=2 passed 140. T=2 gained three tasks
and lost five relative to T=1. The paired difference was −1.22 percentage
points (95% task-bootstrap interval −4.88 to +1.83 in the all-depth report). T=2 used 729.12
seconds of inference. With immediate grading feedback and up to two
retries per failed task, T=1 solved 145 in 699.51 seconds, excluding
grading time. [Paired scores](results/humaneval-t1-vs-t2.json)
and [stock grading results](results/humaneval-t1.json).

T=3 passed 151/164 base tasks and 141/164 HumanEval+ tasks. Its paired
difference from T=1 on HumanEval+ was −0.61 percentage points (95%
task-bootstrap interval −3.66 to +2.44). The target gain of five points
was missed. Sequential first attempts yielded 976, 691 and 488 successful
tasks per inference hour for T=1, T=2 and T=3 respectively. Under the
individual T=3 task deadlines, replaying the recorded T=1 retries solved
141 tasks in 617.00 seconds, versus 1,040.27 seconds for T=3. The replay
assumes immediate grading. [All-depth scores and retry budgets](results/humaneval-all-depths.json)

The official per-task grades show that T=3 solved three tasks missed by T=1
and lost four that T=1 solved. Both passed 138 and both missed 19.
T=2 gained three and lost five relative to T=1, with 137 joint passes
and 19 joint failures. Each comparison uses the same 164 task IDs. [Per-task base and plus grades for all first attempts](results/humaneval-first-attempts.csv)

The official evaluator scored the
canonical solutions 164/164 and the negative control 0/164 on both the base
and extended tests. The 128K tool-call observation below comes from a live
T=3 server. [Scorer controls](results/evalplus-controls.json)

On the same 164-task
HumanEval+ Direct suite, the adapter publisher reports 127 stock successes and
128 at T=3 with FP8 base weights. A five-percentage-point gain on this suite
requires at least nine additional successes. The publisher's most improved
coding workload was a separate 60-task LiveCodeBench v6 sample. [Pinned adapter card](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/7b08957d6bf36562a825e3c248285c37f6c361b6/README.md)

The adapter project used the first 20 rows of its HumanEval+ Parquet file as
development canaries. Its merge-data builder compares the first 200
whitespace-normalized characters of user prompts against its evaluation lists.
This documents a partial overlap check. Training independence for all 164
tasks, including base-model pretraining, remains unknown. [Canary construction](https://github.com/jasontitus/loopedqwen-next/blob/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe/scripts/build_phase1_datasets.py) · [Training prompt filter](https://github.com/jasontitus/loopedqwen-next/blob/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe/scripts/build_gate2_and_merge_datasets.py)

Excluding any 20 tasks from the 164 paired grades leaves 144 tasks.
Even if the exclusion removed every T=3 loss and retained all three gains,
the observed T=3 advantage could reach only 3/144, or +2.08 percentage
points. Removing the gains and retaining all four losses yields the other
extreme, −2.78 points. Thus excluding the 20 development canaries could
not bring these runs to the +5-point target, regardless of their identities.
These bounds describe the observed grades only. [Paired first-attempt grades](results/humaneval-first-attempts.csv)

The collector uses all 164 HumanEval+ v0.1.10 tasks and expects the official
compressed dataset SHA-256
`272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101`.
The scorer source is pinned to EvalPlus commit
`26d6d00bb1fd0fa37f39c99d5290da67891d1c5e`. The evaluation must use a Docker
image built from that checkout, with its image ID recorded before scoring.
EvalPlus and its published HumanEval+ dataset card identify Apache-2.0. [EvalPlus source](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e) · [Dataset card](https://huggingface.co/datasets/evalplus/humanevalplus)

The collector asks each locally hosted model for a complete Python solution,
using identical task text, greedy decoding, and output budget. It preserves
unmodified response content in `T1.jsonl`, `T2.jsonl`, or `T3.jsonl`. Invalid
syntax, Markdown, empty answers, and request errors are preserved as submissions
and count as failures. Full responses, request errors, task prompt hashes,
elapsed wall time, and API usage are recorded separately. Manifests carry
operator-supplied engine, model, adapter, and chat template provenance. Verify
those hashes against the loaded server before starting. The API must use the
same chat template and settings for all modes.

Download the dataset and prepare the evaluator once, before isolation. On
PowerShell, from the repository root and with Docker available, run the
following using local paths for the checkout and results directory.

```powershell
$ref = 'C:\path\to\evalplus'
$out = 'C:\path\to\quality-results'
New-Item -ItemType Directory -Force $out | Out-Null
git clone https://github.com/evalplus/evalplus $ref
git -C $ref checkout 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e
curl.exe -L --fail -o "$out\HumanEvalPlus.jsonl.gz" https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz
docker build -t looped-evalplus-pinned $ref
docker image inspect looped-evalplus-pinned --format '{{.Id}}'
```

Record that image ID with the run. Docker build resolves external dependencies,
so retain the built image for reproduction. Create one UTF-8 JSON configuration
per mode, using the same engine revision, model revision, model hashes, chat
template hash, model name, and output budget. The model SHA field can hold a
list of shard hashes. Set both adapter fields to null for T1. Set them to the
actual adapter revision and hashes for T2 and T3.

```json
{"mode":"T1","engine_revision":"<commit>","engine_sha256":"<hash>","model_revision":"<revision>","model_sha256":["<shard-1>","<shard-2>"],"adapter_revision":null,"adapter_sha256":null,"chat_template_sha256":"<hash>","model_name":"<server-model-id>","max_tokens":1024}
```

Load each mode in turn and collect it into the same results directory. Capture
the engine's startup log and effective configuration outside this script. The
collector only accepts a loopback HTTP endpoint and does not restart a server.

```powershell
python tools/looped_qwen4/paired_eval.py collect --dataset "$out\HumanEvalPlus.jsonl.gz" --config "$out\t1-config.json" --url http://127.0.0.1:8080 --output $out
python tools/looped_qwen4/paired_eval.py collect --dataset "$out\HumanEvalPlus.jsonl.gz" --config "$out\t2-config.json" --url http://127.0.0.1:8080 --output $out
python tools/looped_qwen4/paired_eval.py collect --dataset "$out\HumanEvalPlus.jsonl.gz" --config "$out\t3-config.json" --url http://127.0.0.1:8080 --output $out
```

Score each submission with the recorded image ID. The wrapper mounts only the
verified dataset, the original submission file and a fresh result directory.
It starts two EvalPlus workers under an unprivileged account with networking
disabled, a read-only root filesystem, a four-CPU limit and 4 GiB of memory.
Before retaining the result, it verifies the official dataset hash, task
coverage, scored source and base/plus statuses. It records the image ID and
artifact digests in a companion scoring manifest.

```powershell
$image = '<recorded-image-id>'
foreach ($mode in @('T1','T2','T3')) {
  python tools/looped_qwen4/score_humaneval.py --image $image --dataset "$out\HumanEvalPlus.jsonl.gz" --samples "$out\$mode.jsonl"
  if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $mode" }
}
python tools/looped_qwen4/paired_eval.py report --directory $out
```

The report requires complete task coverage, verifies official dataset hashes
and scored solutions, checks paired prompts and common settings, and computes
pass@1, task throughput, median successful response time, output tokens when
reported by the server, and paired bootstrap confidence intervals. Capture any
failures, including evaluator errors, alongside the result files. The collector
makes no automatic retries. To compare measured T1 retries against each loop
mode's per-task wall-clock budget, repeat the T1 collection and official scoring
in separate directories, then pass each directory as `--retry-directory` to
`report`. Greedy retries can repeat the same result. Report how many retry
rounds were supplied and whether later attempts fit the matched budget. An
attempt exceeding the remaining budget counts as attempted and failed, with
elapsed time charged through the deadline. The report counts retry attempts,
timeouts, and tasks that exhausted the supplied attempts with time remaining.
Tokens per successful solution include tokens spent on failed attempts when
all counts are known. They remain unavailable for a truncated attempt because
its partial token count is unknown. Empty responses and transport failures do
not count as valid Python syntax.

Separate suites below measure agentic coding, long-context retrieval and tool
calling. A conclusion across all three depths requires completed paired runs.

## Agentic repository tasks

`tools/looped_qwen4/agentic_eval.py` contains 20 synthetic, deterministic
repository tasks. Eight ask for arithmetic bug diagnosis and repair, four
require coordinated contract and client changes, four ask for tests that kill
known mutants, and four review purpose-built least-privilege configurations.
Each task supplies a fresh in-memory repository. The tool interface only lists,
reads, and edits existing virtual files and submits the result. It exposes no
shell or host file access. Arithmetic grading uses a restricted AST interpreter
with integer addition, subtraction, and multiplication. No generated code is
executed. Interface and security checks compare JSON values. Test-generation
checks validate each case against a fixed function and require a mutant to be
killed. These fixtures are small and do not replace real repository tasks.

Run the built-in fixture checks and, with an isolated model instance for each
mode, collect sessions with the same configuration files used above.

```powershell
python tools/looped_qwen4/agentic_eval.py --self-test
python tools/looped_qwen4/agentic_eval.py --url http://127.0.0.1:8080 --config "$out\t1-config.json" --output $out
python tools/looped_qwen4/agentic_eval.py --url http://127.0.0.1:8080 --config "$out\t2-config.json" --output $out
python tools/looped_qwen4/agentic_eval.py --url http://127.0.0.1:8080 --config "$out\t3-config.json" --output $out
```

Each record preserves task and initial-file hashes, model messages, final
virtual files, tool call and failure counts, usage returned by the API, elapsed
wall time, submission status, and outcome. Manifests record model and adapter
provenance, generation settings, tool-turn budget, and suite hash. Compare
manifests and task hashes before interpreting paired results. Each task gets a
separate message history. Capture server startup configuration and ensure the
model instance is isolated from other users and sessions. The fixture
self-check and mock tool-call sessions passed. T=1 and T=2 completed all
20 tasks. [Paired agentic results](results/agentic-t1-vs-t2.json)

Repeat the T=1 collection in a fresh output directory per retry round using
the same runtime settings and a fresh slot. The paired report checks the
suite, tool schema, system instruction, initial files, prompts and runtime
provenance. It reports time, tokens and calls spent on all attempts per
successful task. A T=1 attempt that crosses the matched deadline counts as
unsuccessful. Its partial token and tool-call costs are unknown. The paired
95% interval resamples the 20 task identities with replacement.

```powershell
python tools/looped_qwen4/agentic_report.py --directory $out --retry-directory "${out}-retry1" --retry-directory "${out}-retry2" --output "$out/agentic-summary.json"
```

The paired retrieval, cross-file reasoning and tool-argument workload uses 20 cases at each of 32K, 64K and 128K combined context. Its three offline tests passed. T=1 completed all 60 cases. [Long-context quality methodology and results](long-context-quality.md)

## Observed multi-turn tool call at 128K

In the first stability cycle with T=3, F16 KV and greedy decoding, the first
request had 130,659 input tokens. The model returned the correct marker and
called the tool with its exact argument in 66 output tokens. The follow-up
explicitly requested the same call again. Of its 130,753 input tokens,
130,654 came from the prefix cache. The model mentioned the correct marker
but emitted only text and exhausted its 128-token output budget. The server
reported `finish=length`. The follow-up counts as a failed tool call. This
single conversation does not establish a difference between depths.
The engine and adapter match the T=3 F16 benchmark build. [Build and model metadata](results/candidate-f16-t3.json)

To replay the first stability conversation at each depth, launch each server
with the same GGUF, chat template, F16 cache, six threads, a context capacity of
131,072 tokens and a single sequence slot. Set the server alias, endpoint port and
PID to the running instance. Use a fresh output path for each arm.

```powershell
python tools/looped_qwen4/soak.py --model qwen4-35b-a3b --port 8190 --pid $serverPid --cycles 1 --log D:/eval/t1-tool-cycle.jsonl
python tools/looped_qwen4/soak_summary.py D:/eval/t1-tool-cycle.jsonl
```

The first user prompt and marker are fixed. Later requests include the actual
assistant reply and any tool result from that arm, so rendered token counts
can differ between depths. Compare the recorded token counts, stop reasons
in the server log, prefix hits, tool names and arguments. A failed check
returns a nonzero status. A final `finished` event distinguishes a completed
cycle with unsuccessful model responses from an interrupted run.

Fixed-cycle mode also issues a follow-up with an identical assistant history in every arm. It uses the exact marker as the preceding assistant response. The `fixed_history_tool` record captures the input count, output blocks, stop reason and exact-argument result separately from the natural conversation.

In one completed F16 cycle per depth, T=1 missed the recall marker and
T=2 returned it. Both produced the expected natural-history and fixed-history
tool calls, finished the long-generation check, and returned each client's
own marker in all four isolation probes. Cycle duration was 351 seconds
for T=1 and 509 seconds for T=2. One cycle per depth does not establish a
reliability rate. [Cycle results and trace hashes](results/matched-tool-cycle.json)

### Arithmetic grader limitation

During the first T=1 agentic run, the predeclared grader accepted 18 of 20
submissions. On `repair_offset`, the model read and submitted the required
file with the requested signature and the expression `coordinate + offset`.
It also included a function docstring. The grader requires a single return
statement in the function body and rejected this correct implementation.
Keep the original score for paired comparisons and identify docstring-only
rejections separately in every arm. T=2 also submitted the correct
expression with a docstring and received the same rejection.
On `security_storage`, T=1 stopped
issuing tool calls before submission. The latter failure is independent of
the arithmetic grader.

### T=1 agentic retries

Replaying the three recorded attempts in order and stopping each task at
its first accepted submission gives the following cumulative costs. The
replay assumes an evaluator can identify a failed submission immediately.
Times sum the recorded per-attempt wall times for the attempts selected.

| Maximum attempts per task | Accepted tasks | Attempts used | Total seconds | Tool calls |
| --- | ---: | ---: | ---: | ---: |
| 1 | 18/20 | 20 | 112.36 | 101 |
| 2 | 18/20 | 22 | 123.70 | 110 |
| 3 | 19/20 | 24 | 132.76 | 119 |

The third attempt recovered `security_storage`. All three attempts at
`repair_offset` failed the original grader.

T=2 passed 19/20 on the first attempt in 177.67 seconds with 109 tool
calls. Its one additional success over the original T=1 was
`security_storage`. The paired difference was +5 percentage points,
with a task-resampled 95% percentile interval from 0 to +15 points. This
interval covers variation across the 20 fixed tasks and excludes generation
variability within a task. The recorded T=1 retry policy reached the same
19 successes in 132.76 seconds. [Paired scores and provenance](results/agentic-t1-vs-t2.json)

T=3 passed the same 19 tasks as T=2 in 244.80 seconds with 102 tool
calls. Its only failed submission was `repair_offset`. T=3 therefore
added 67.13 seconds over T=2 for the same first-attempt score. The
pooled T=1 retry result above allows time saved on one task to be spent
on another. With a separate time limit for each task equal to that
task's measured T=3 latency, replaying the T=1 attempts yielded 18/20
in 129.84 seconds with four retries and two timed-out attempts. Using
each task's T=2 latency yielded 18/20 in 123.41 seconds with three
retries and two timed-out attempts. [All-depth scores and replay results](results/agentic-all-depths.json)

### Greedy coding repeatability

Across three T=1 HumanEval runs, all 164 task IDs and prompt hashes
matched. The submitted Python source was identical across all three runs
for 94 tasks. The table compares submitted strings and Python syntax trees
(excluding source locations). Tree comparisons require both submissions
to parse. Functional correctness is evaluated separately by EvalPlus.

| Runs compared | Identical source / 164 | Both parse / 164 | Identical trees among parseable pairs |
| --- | ---: | ---: | ---: |
| Original and retry 1 | 106 | 153 | 110/153 |
| Original and retry 2 | 109 | 153 | 112/153 |
| Retry 1 and retry 2 | 113 | 150 | 113/150 |

### Cost of retrying failed HumanEval+ tasks

The initial T=1 run solved 142 of 164 tasks on the extended tests. In an
offline replay, a failed task receives its next recorded attempt, and a
passing task stops. The replay assumes access to the official test outcome
after each submission. Times sum request durations and exclude grading.

| Maximum attempts per task | Tasks solved | Requests | Inference seconds | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| 1 | 142 | 164 | 523.67 | 34,438 |
| 2 | 144 | 186 | 619.48 | 41,183 |
| 3 | 145 | 206 | 699.51 | 46,823 |

Pooling inference time across tasks allowed three T=1 attempts on each
remaining failure within either looped run's total inference time. Enforcing
each task's individual T=3 deadline instead yielded 141 successes, matching
T=3. [Individual run scores](results/humaneval-t1.json) · [Per-task deadline replay](results/humaneval-all-depths.json)

## Five-suite Q8_0 pilot

The paired T=1, T=2 and T=3 run covers 153 tasks per depth across MATH-500, MuSR, LiveCodeBench, BFCL Multi-Turn Base and RULER. It includes task-level gains and losses, measured latency and scoring limits. [Reasoning benchmark report](reasoning-benchmarks.md)
