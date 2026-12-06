# Correctness evidence

## Adapter operators

All four pinned exports were checked on the RTX 4070 Ti against the CPU PyTorch workspace and mixer classes from loopedqwen-next at 8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe. Inputs have 33 token rows and 8192 values per row. The cases include zero input, differing scales per HC stream, a partial tile, both extra passes and every mixer. Each scalar must satisfy |actual − expected| ≤ 1e−5 + 1e−4 × |expected|. BF16 projection weights can be represented exactly in the FP32 reference. Reduction order and fused arithmetic can differ.

| Depth | Exports tested | Operator arrays | Largest absolute error |
|---|---|---:|---:|
| T=2 | Sushi and MLX | 10 | 2.861023e−6 |
| T=3 | Sushi and MLX | 20 | 1.907349e−6 |

The bundle tests also load each actual file and exercise depth disagreement, missing files and unknown metadata. Byte-for-byte SHA-256 verification covers names, shapes, dtypes and absent LoRA tensors for the four allowed artifacts. Native parsing separately checks extents and non-finite values.

## Reproduction

Check out the pinned sources in design.md and download the sidecars as described in implementation.md. Use the following commands for each depth and each storage layout, with the corresponding MLX oracle directory.

```powershell
python tools/looped_qwen4/adapter_fixtures.py --checkout C:\refs\loopedqwen-next --adapter adapters/mlx/default_t2 --output C:\fixtures\t2
$env:STRATA_TEST_LOOP_FIXTURES = 'C:\fixtures\t2'
$env:STRATA_TEST_LOOP_ADAPTER = 'adapters/sushi/default_t2'
cargo test --release --locked --lib adapter_ops_match_reference -- --ignored --nocapture
$env:STRATA_LOOP_BUNDLES = 'adapters'
cargo test --release --locked --test loop_adapter -- --include-ignored
```

For the checkpoint/reset tests, set `STRATA_LOOP_GGUF` to the first GGUF shard and `STRATA_LOOP_BUNDLES` to the adapter directory containing `sushi/default_t2` and `sushi/default_t3`. Reserve one CUDA device and run the three depth cases sequentially:

```powershell
cargo test --release --locked --test loop_state -- checkpoint_and_reset --ignored --nocapture --test-threads=1
```

Each case compares all vocabulary logits after checkpoint restoration, reset, and prefix replay using fixed token IDs. Running an operator test alone cannot detect a stale CPU expert mailbox, an incorrect RoPE position, or a shared KV cache.

The 1,024-token replay uses deterministic synthetic token IDs, a 1,019-token
checkpoint and a five-token suffix. It compares the next-token logits
before decoding and after each of four identical continuation tokens. The engine test sets `adapt_every` and `short` to zero.
On Windows with the RTX 4070 Ti and the two-shard UD-Q4_K_M model,
all three depth cases passed in 106.93 seconds. Every compared vocabulary
logit matched exactly, including each of the four forced decode steps.
The streaming benchmark uses rendered coding prompts, a 131,072-slot
server and longer generation; it still exhibited cold/repeat divergence.
[Observed cold and repeated coding outputs](benchmarks.md)

The separate ignored test `long_prefix_replay_t3` uses a 131,072-position engine, a 130,654-token checkpoint and a 99-token suffix. To reproduce the measured cache precision on Windows, set `$env:STRATA_KV_K = "f16"` and `$env:STRATA_KV_V = "f16"` in the test shell. Run `cargo test --release --locked --test loop_state -- long_prefix_replay_t3 --exact --ignored --nocapture` on an exclusive GPU. It uses synthetic token IDs and compares every logit before and after one forced decode step.

On Windows with the RTX 4070 Ti, engine commit `f274a6172162f3b33451b0384347edca55ab77a0` passed this test in 178.73 seconds with the two-shard UD-Q4_K_M model and F16 KV (4,608 MiB). Cold and warm logits matched exactly at both observations. This synthetic engine-level case does not exercise chat rendering, tool parsing or adaptive expert placement.

## GGUF hyper-connection weight layout

At physical layer 0, all 8,192 GGUF attention hyper-connection normalization coefficients exactly matched the effective Transformers scale (one plus the BF16 parameter converted to FP32). For the feed-forward hyper-connection, dequantizing `blk.0.hc_ffn_down_inject.weight` from Q8_0 yielded 260 rows of 8,192 elements. Comparing its first 256 rows against `mlp_hyper_connection.input_mix_weight_down.weight` gave an RMSE of 0.000565 and cosine similarity of 0.999955. Shifting the comparison by four rows reduced cosine similarity to 0.013441. This checks the down-projection placement at layer 0. The four remaining injection rows were outside this comparison.

## Full-model reference trace

The pinned BF16 CPU reference and UD-Q4_K_M CUDA engine both predicted token 314 after the same 39 input IDs. The first observed difference was already present at the prelude exit (cosine similarity 0.9827), before the adapter operated. At T=3 the three core exits had cosine similarities of 0.9658, 0.9674 and 0.9611. These cross-precision measurements cover the last position of one sequence.

| Depth | Boundaries compared | Logit RMSE | Total variation | Shared top-five IDs |
| --- | ---: | ---: | ---: | ---: |
| T=1 | 5 | 0.2208 | 0.0957 | 4 |
| T=2 | 16 | 0.2562 | 0.0902 | 5 |
| T=3 | 27 | 0.2845 | 0.1046 | 5 |

Across the three BF16 runs, each 8,192-element vector at the prelude exit, first core entry and first core exit was byte-identical across depths. Comparing the BF16 mixer inputs and outputs on this token also confirmed a change at every scheduled mixer. The number of changed elements ranged from 1,769 to 3,320 per mixer. The top-five order also matched at both loop depths. [Full per-boundary measurements and reference metadata](results/bf16-cuda-39.json)

Subtracting each mixer's input from its output isolates the update in the recorded activations. The table gives the range across layers 15, 19, 23 and 27 for the last token. Each engine used its own upstream activations. BF16 rounding at the two capture points and the different base weights both affect this comparison.

| Depth and core execution | BF16/CUDA update cosine similarity | CUDA/BF16 update L2 norm ratio |
| --- | ---: | ---: |
| T=2, second | 0.770 to 0.822 | 0.942 to 1.011 |
| T=3, second | 0.666 to 0.744 | 1.026 to 1.116 |
| T=3, third | 0.787 to 0.821 | 0.923 to 1.021 |

For the 39-token same-GGUF scalar/CUDA comparison, all three depths agreed
on the final greedy token. Within each engine, the three depth settings
produced byte-identical last-token FP32 vectors at the prelude exit, first
core entry and first core exit (8,192 values at each boundary).
Full-vocabulary total variation distance after
softmax was 0.1035 at T=1, 0.0876 at T=2 and 0.0848 at T=3. At T=1, for
example, the leading token received 5.70% probability on the scalar path
and 7.23% on CUDA. These values describe the last position of this one input.
[Per-depth top-five IDs and probabilities](results/scalar-and-adapter-parity.json)

The GGUF stores the PLE lookup table `per_layer_token_embd.weight` as
IQ4_NL. A CPU diagnostic compared rows 0, 625014 and 1250027 from each
of the 128 pinned BF16 PLE partitions to the corresponding global GGUF
rows (`partition * 1250028 + row`), dequantized with Python gguf 0.17.1.
Across 49,152 weights the RMSE was 0.018770, reference RMS was 0.246761,
maximum absolute difference was 0.065681 and cosine similarity was
0.997107. This deterministic weight sample measures table quantization
before the reference computes activations.

Set `LOOPED_QWEN_REFERENCE` to the pinned loopedqwen-next checkout when
running `python -B tools/looped_qwen4/test_mapped_reference.py` to include
the miniature BF16 pass-order test. It exercises the reference controller
at all three depths with four randomly initialized physical layers and
checks where the trained architecture applies a cross-pass mixer.

The CPU oracle's mapped-loader regression passed on Windows with Python
3.12.8, torch 2.10.0, transformers 5.26.0, numpy 2.5.5 and safetensors
0.8.0. Reproduce this check in a separate validation environment:

```powershell
py -3.12 -m venv D:/eval/oracle-env
$python = 'D:/eval/oracle-env/Scripts/python.exe'
& $python -m pip install torch==2.10.0 transformers==5.26.0 numpy==2.5.5 safetensors==0.8.0
& $python -m unittest discover -s tools/looped_qwen4 -p test_mapped_reference.py
```

The Python probe requires the official BF16 checkpoint at revision `849378c8db0d4537b7c6731738147378729d8920`, the pinned reference checkout, matching Transformers support, both checkpoint files (`ckpt_best.safetensors` and `ckpt_best.json`), and a JSON array of up to 1024 token IDs. It checks the SHA-256 of each of the 33 weight shards, the base configuration, the weight index, and both adapter files. The official shards total 113,646,722,552 bytes. The probe accepts a CUDA or CPU device. CPU mode maps frozen text weights read-only and gathers PLE rows from the 128 original shards in numeric order. This avoids building a contiguous PLE tensor and loading unused vision or NextN weights. The test in test_mapped_reference.py compares every output logit and boundary PLE indices to ordinary Transformers loading on a seeded four-layer model, with exact agreement. The complete snapshot must fit on disk. The CPU path produced all three full-model traces on Windows.

The Windows CPU reference environment uses Torch 2.10.0 and Transformers 5.26.0. This Transformers release calls the QSA limit `token_budget`. The pinned loop wrapper reads `block_topk`. The probe supplies the equivalent 512 complete groups (2048 tokens divided by four), checks the division is exact and rejects incompatible limits. A seeded four-layer synthetic Qwen4 with PLE, GDN and QSA produced finite outputs at T=1, T=2 and T=3 in this environment. At T=1 all eight argmax IDs matched the native Transformers forward and the BF16 maximum absolute logit difference was 0.0009765625. The synthetic model verifies API compatibility only.

To reproduce the 39-token input used on the RTX 4070 Ti workstation, run the following in PowerShell. Use an existing fixture directory. The input contains token IDs directly and bypasses tokenization.

```powershell
python -c "import json, pathlib; pathlib.Path(r'C:\fixtures\ids.json').write_text(json.dumps([100 + (73 * i) % 1024 for i in range(39)]), encoding='ascii')"
```

Use the same sequence and depth for both captures. On the 12 GB workstation, pass `--device cpu` to the Python command to run the BF16 reference using system RAM. The Rust capture uses CUDA.

```powershell
python tools/looped_qwen4/model_fixtures.py --checkout C:\refs\loopedqwen-next --base C:\models\qwen4-bf16 --checkpoint C:\adapters\ckpt_best.safetensors --token-ids C:\fixtures\ids.json --depth 2 --device cuda --output C:\fixtures\reference-t2.safetensors
$env:STRATA_LOOP_TRACE_IDS = 'C:\fixtures\ids.json'
$env:STRATA_LOOP_TRACE_DEPTH = '2'
$env:STRATA_LOOP_TRACE_OUTPUT = 'C:\fixtures\candidate-t2'
$env:STRATA_TEST_LOOP_ADAPTER = 'C:\adapters\sushi\default_t2'
$env:STRATA_LOOP_GGUF = 'C:\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
cargo test --release --locked --lib gpu_model::loop_trace::export_loop_trace -- --ignored --exact
python tools/looped_qwen4/compare_traces.py C:\fixtures\reference-t2.safetensors C:\fixtures\candidate-t2
```

The ignored Rust test writes last-token FP32 tensors at the prelude exit, workspace and mixer outputs, core entries and exits, coda exit, and final logits to a new directory. The capture code is compiled only for library unit tests. The comparison rejects mismatched token IDs, tap sets, shapes, or non-finite values and reports maximum absolute error, RMSE, cosine similarity, and the top five token IDs. Run T=1 first to characterize ordinary Q4 quantization differences before analyzing the additional passes. An exact synthetic comparison and a mismatched-token rejection were exercised at each depth.

### Same-GGUF scalar comparison

Appending the shared greedy token 314 to the 39-token input and recomputing both the BF16 CPU reference and scalar GGUF paths produced the same next token 279 at every depth. The logit RMSE was 0.2969, 0.2647 and 0.2930 respectively. This validates two consecutive greedy decisions on one sequence with full-prefix recomputation. CUDA incremental decoding at the second position remains unverified against BF16. The three ignored checkpoint replay tests now print the CUDA greedy token after stepping token 314 and compare all incremental logits with a fresh 40-token prefill. Run the tests serially with the pinned GGUF and F16 KV using the replay configuration above. The extended tests compiled on Windows. The new assertions await a GPU run. [40-token comparison](results/bf16-scalar-40.json)

The optional scalar trace uses the existing CPU physical-layer operators with the same quantized GGUF and the pinned PyTorch entry/mixer classes on CPU. It runs the rows of a single prompt in token order within each physical layer, initializes separate DeltaNet/QSA history for every core pass, and keeps positions fixed across passes. T=1 must reproduce the ordinary scalar `Model::step` logits exactly. The CPU engine accumulates in FP32 and stores FP32 recurrent/attention state. Compare its trace with the F16-cache CUDA trace at T=1 before interpreting extra-pass errors.

Set the trace variables above and point `STRATA_TEST_LOOP_ADAPTER` at the **full MLX** sidecar for the selected depth. The CUDA trace can use its corresponding compact Sushi export.

```powershell
$env:RAYON_NUM_THREADS = '6'
$env:STRATA_LOOP_PYTHON = 'C:\reference-env\Scripts\python.exe'
$env:STRATA_LOOP_CHECKOUT = 'C:\refs\loopedqwen-next'
$env:STRATA_TEST_LOOP_ADAPTER = 'C:\adapters\mlx\default_t2'
$env:STRATA_LOOP_TRACE_OUTPUT = 'C:\fixtures\scalar-t2'
cargo test --release --locked --lib model::loop_oracle::export_scalar_loop_trace -- --ignored --exact
python tools/looped_qwen4/compare_traces.py C:\fixtures\scalar-t2 C:\fixtures\candidate-t2
python tools/looped_qwen4/adapter_fixtures.py --checkout C:\refs\loopedqwen-next --adapter C:\adapters\mlx\default_t2 --native-trace C:\fixtures\candidate-t2 --output C:\fixtures\operator-replay-t2
```

The last command isolates adapter arithmetic on actual GPU activations. It reports every workspace entry and mixer separately and fails on any element outside the FP32 operator tolerances.

## Reliability session

Start a dedicated single-slot server with the desired adapter, F16 KV, six threads, 131072 context and an empty --slot-save-path directory for the erase endpoint. Install psutil 7.2.2 in the test environment. Run the soak driver against that process.

```powershell
python tools/looped_qwen4/soak.py --port 18082 --pid <server-pid> --model <served-alias> --log <new-output.jsonl> --seconds 7200
```

The driver verifies the PID owns the port, measures the rendered input length, checks a conversation-specific marker and exact tool arguments, requires a cache hit, disconnects a streaming response and erases the slot. Its JSONL samples process RSS, system memory, device memory, expert counts and prefix hits between requests. Retain server logs and review memory after resets and CUDA diagnostics before accepting a run. A sample taken after a request is not a peak allocation measurement. During the first T=3 F16 cycle, the server emitted 256 tokens after a 130,777-token input. Following a separate client disconnect, erase cleared 130,618 tokens in 62 ms and the server accepted another 130,659-token input. This single cycle provides no long-term memory bound. The follow-up tool-call outcome is recorded in the [quality evaluation](quality-evaluation.md).

## Windows release verification

The candidate passed all 63 binary unit tests, both adapter integration tests (including the four downloaded sidecars), the logical schedule test, seven CPU worker tests, eight server module tests, and the tokenizer integration test with the target GGUF. The quality harness passed seven offline tests and 20 agentic fixture self-checks. Model quality scores require generated responses from the three real inference modes.

Standard Clippy stops on the pre-existing approximate logarithm constant in src/host_attn.rs at line 63. Allowing that single lint for the diagnostic run completed with warnings. The full regression suite and whole-model runtime matrix remain outstanding.

## Full-GGUF short-context evidence

On the RTX 4070 Ti with the pinned UD-Q4_K_M shards and F16 KV, all three depths passed checkpoint/restore, reset, split prefill, decode continuation and warm prefix branching for a 39-token input. The test checked the entire 248320-logit vector for exact equality. On the captured last token, all 8192 FP32 HC values matched across depths at the prelude exit, first core entry and first core exit. The second and third passes changed the final logits. These comparisons cover single-slot replay and the shared first pass. Independent BF16 comparison, long-context quality and cancellation stability remain separate gates. [Per-boundary results](results/first-pass.json)

Against unmodified upstream, the same F16 stock candidate with deterministic expert placement matched all eight argmax tokens and all 40 recorded top-five token IDs and log probabilities. Adaptive mixed CPU prefill showed run-to-run variation on upstream. For T=3, the 1024-context Q8 run allocated 19 MiB of KV versus 36 MiB for F16 and matched all eight F16 argmax tokens. Thirty-five of 40 top-five IDs overlapped. The two cache formats permitted different numbers of resident experts. [Score comparisons](results/teacher-score.json)

The scalar GGUF oracle and CUDA prefill selected token 314 after the same
39 input tokens at all three depths. Final-logit RMSE was 0.2884 for T=1,
0.2586 for T=2 and 0.2299 for T=3. The first recorded difference occurs at
the prelude exit, before the adapter executes. For the CUDA workspace and
each mixer, replaying the measured input in the pinned PyTorch implementation
matched all 8,192 values per operation at absolute tolerance 1e-5 and relative
tolerance 1e-4. Across five T=2 operations and ten T=3 operations, maximum
absolute error was 9.54e-7. This comparison covers the final input position.
[Per-operation errors, boundary metrics and token IDs](results/scalar-and-adapter-parity.json)

On Windows, the model-independent server integration run reported 38 passed,
one failure and four filtered model-dependent scenarios. The existing
`a_running_prompt_keeps_the_stream_alive` test observed two SSE keep-alive
comments while expecting three after a 330 ms task. Four of five isolated
candidate repeats passed. The unmodified upstream control at
`90be912bfd76ed0a8ac62f86e9b8beebeabbc82b` reproduced the identical failure
on its first run. Both the test and the keep-alive implementation match upstream.
Linux release library tests reported 259 passed and seven ignored after checking
registration of the new CUDA kernel on all three architecture lists.

## Cross-platform regression scope

The Linux integration command ran 40 test binaries or groups with Rust 1.100
and release flags targeting x86-64-v3. With the Windows working tree mounted
into the container, the Rust harness counted 583 passes, four failures and 22
ignored. Some device- and model-gated tests return success after logging a
skip. The four failures were the generated GLSL table check and the three
shell benchmark tests. Both affected suites passed when rerun on an archive
exported with `git -c core.autocrlf=false archive`; the table and shell script
were verified byte-for-byte against their Git blobs.

All 76 Vulkan shader sources compiled with shaderc 2026.4 and glslang 16.4.
Fifty outputs differed byte-for-byte from the committed SPIR-V. Shader
sources, committed binaries and generation script are identical to upstream.
Debian Bookworm's glslc lacked GL_KHR_cooperative_matrix. The backend rejected
Mesa llvmpipe as a CPU device, so this run measured compilation only.

On Windows the actual Inkling 2 Mini UD-Q4_K_M CPU chunked-prefill test passed.
With the target Qwen4 UD-Q4_K_M loaded on CPU and looping disabled, greedy
decode produced the expected next token in `qwen4_greedy_paris`. The stock
MTP regression accepted 21 of 33 drafts (63.6%) on its fixed story prompt
with six CPU threads. Loop mode rejects MTP.
With the real Qwen4 GGUF loaded on CPU, the server returned the expected HTTP
400 for unsupported image input on both tested routes. Six newly added Rust
files passed rustfmt directly. Workspace-wide rustfmt also reports differences
on the unmodified upstream baseline.

### Windows CUDA regression run

On commit `c423b4d`, Windows release library tests passed 255 cases with
seven ignored in the default run. The opt-in trunk compatibility test also
passed with the actual UD-Q4_K_M GGUF. Both loader integration tests passed
when run with the pinned sidecars, including depth mismatch rejection on
all four bundles. These counts exclude the separately executed CUDA replay
and model trace tests.

On the RTX 4070 Ti, the Qwen4 CPU/CUDA comparison and the Inkling regression
passed with real model weights. Both Q8 KV tests passed, including the
multi-slot comparison. With looping disabled, the Qwen4 server passed
`serve_slot_save_restore`, `serve_parallel_smoke` and
`serve_auto_unload_loads_again_on_a_chat`. These server tests exercise stock
behavior. Loop-mode cancellation, reset and concurrent client observations
are recorded separately in the [128K stability results](results/stability-t3-f16.json).

### Loop-disabled Qwen3.6 MoE regression on Windows

The release integration binaries ran with `STRATA_MODEL` set to the Qwen3.6-35B-A3B UD-Q2_K_XL GGUF from [the pinned model revision](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d). The 12,574,128,416-byte file matched SHA-256 `ed7cda7e38985b4fcff76475865135039641d2bfbac3c169df15ca770f37fb0c`. The CPU greedy test predicted token 11751 (` Paris`), and the batched-prefill comparison passed. Fast CPU expert outputs had relative errors of 0.0120, 0.0136 and 0.0148 at layers 0, 17 and 39, below the test threshold of 0.02.

The GGUF, model and CPU MoE binaries reported 20, 7 and 3 tests passed respectively, with four ignored across the binaries. The model binary also returned success for architecture-specific optional tests whose inputs were unavailable. Its aggregate count does not establish Qwen4 coverage.

A separate explicit run of the ignored Qwen3.6 CPU MTP regression accepted 24 of 25 draft tokens (96%, required at least 60%). The loop-disabled 39-token prefill regression checked exact final logits, token and RoPE positions, and logits from one subsequent decode step.
