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

For the checkpoint/reset test, set STRATA_LOOP_GGUF to the first local shard, use an exclusive CUDA device and run `cargo test --release --locked --test loop_state -- --ignored --nocapture`. It compares all vocabulary logits after a checkpoint and reset using fixed token IDs. Running an operator test alone cannot detect a stale CPU expert mailbox, an incorrect RoPE position, or a shared KV cache.

## Full-model reference trace

The optional model_fixtures.py probe takes a local BF16 Qwen4-35B-A3B checkpoint, matching Transformers support, the pinned reference checkout, a local ckpt_best.safetensors plus ckpt_best.json, and a JSON list of token IDs. It saves last-token HC stacks at prelude exit, each core entry and exit, workspace updates, mixer outputs, coda exit, and final logits. It checks layer visit counts. It requires a reference GPU with sufficient memory for the unquantized model. The local Transformers 4.48.1 lacks Qwen4MoeForConditionalGeneration. Only the command-line parser of this full-model probe has been exercised here.

Base reference revision is 849378c8db0d4537b7c6731738147378729d8920. Keep reference and GGUF logits labeled by precision. Compare T=1 divergence first, then the first additional pass. The Q4 checkpoint, real-model traces, and long-context stability are independent acceptance gates.

## Reliability session

Start a dedicated single-slot server with the desired adapter, F16 KV, six threads, 131072 context and an empty --slot-save-path directory for the erase endpoint. Install psutil 7.2.2 in the test environment. Run the soak driver against that process.

```powershell
python tools/looped_qwen4/soak.py --port 18082 --pid <server-pid> --model <served-alias> --log <new-output.jsonl> --seconds 7200
```

The driver verifies the PID owns the port, measures the rendered input length, checks a conversation-specific marker and exact tool arguments, requires a cache hit, disconnects a streaming response and erases the slot. Its JSONL samples process RSS, system memory, device memory, expert counts and prefix hits between requests. Retain server logs and review memory after resets and CUDA diagnostics before accepting a run. A sample taken after a request is not a peak allocation measurement. Only the harness has been prepared; the two-hour session requires exclusive model capacity.

## Windows release verification

The candidate passed all 63 binary unit tests, both adapter integration tests (including the four downloaded sidecars), the logical schedule test, seven CPU worker tests, eight server module tests, and the tokenizer integration test with the target GGUF. The quality harness passed seven offline tests and 20 agentic fixture self-checks. Model quality scores require generated responses from the three real inference modes.

Standard Clippy stops on the pre-existing approximate logarithm constant in src/host_attn.rs at line 63. Allowing that single lint for the diagnostic run completed with warnings. The full regression suite and whole-model runtime matrix remain outstanding.
