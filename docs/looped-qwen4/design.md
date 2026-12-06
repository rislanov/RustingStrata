# Looped Qwen4 design

The target is the 40-layer Qwen4-35B-A3B trunk. The tested input file header reports 41 blocks, one NextN block, four 2048-wide HC streams and 256 routed experts. The NextN head is outside the schedule. Preserve the GGUF and the physical expert placement.

## Reference revisions

| Source | Revision | License / role |
|---|---|---|
| [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/90be912bfd76ed0a8ac62f86e9b8beebeabbc82b) | 90be912bfd76ed0a8ac62f86e9b8beebeabbc82b | RustingStrata License 1.0, original engine by Vasyl Trefilov |
| [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next/tree/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe) | 8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe | MIT, training math, exporter and vLLM Qwen4 controller |
| [Sushi integration guide](https://github.com/jasontitus/loopedqwen-next/blob/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe/docs/SUSHI_QWEN4_35B.md) | Same revision | Describes Sushi 35dc854a7f59cc20cbf6cb35c6ad4565486d97ef |
| [Sushi](https://github.com/beamivalice/sushi/tree/276492cdd50a3ad1a683af54122ff22de1bf07fb) | 276492cdd50a3ad1a683af54122ff22de1bf07fb | Root MIT license, additional component notices. Reference for v4 and pass state |
| [loopedqwen](https://github.com/jasontitus/loopedqwen/tree/33bc0dacf2509f761767db10661c7701b78a5907) | 33bc0dacf2509f761767db10661c7701b78a5907 | MIT, earlier Qwen3.8 integration. Use next's Qwen4 controller for this architecture |
| [Adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6) | 7b08957d6bf36562a825e3c248285c37f6c361b6 | MIT, four pinned bundles. The native loader pins each manifest and tensor file by SHA-256 |

The pinned [official BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/LICENSE)
and [Unsloth GGUF export](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/LICENSE)
each include a LICENSE file and declare Apache-2.0 in model-card metadata.
The pinned adapter declares MIT in its model card and has no root LICENSE file.
Model and adapter weights are obtained separately from their publishers.

The older Sushi revision described in the integration guide accepts compact bundles and omits delta RMS matching. The current Sushi loader resolves either the bounded gates in the MLX export or their folded equivalents in the compact export. Both manifests request Open-Channel v4. This implementation selects v4 for both exports. Legacy Sushi numerics would require a separate explicit mode.

## Execution and state ownership

| Visits | Physical weights | Persistent state for one sequence |
|---|---|---|
| Prelude 0–11 | Once | One state per layer. PLE and its token history use the GGUF layout |
| Core 12–27, pass 0..T−1 | Same 16 layers and expert cache | Independent KV, QSA ring/pool, DeltaNet matrix and convolution history per applicable layer and pass |
| Coda 28–39 | Once | One state per layer |
| Output | Original HC head | Final stack only |

```text
model instance
  physical layers ───── shared GPU weight handles and host expert pages
  sequence
    token position ──── shared by every visit to the same token
    logical visits ──── own KV/QSA or GDN/conv state and worker mailboxes
    PLE history ─────── prelude
  active batch
    anchor ──────────── prelude exit, held throughout core
    previous ────────── immediately preceding core exit
    current ─────────── four live HC streams
    adapter scratch ─── reused across logical visits
```

At T=1 the original path runs 40 layers. T=2 runs 56 visits and T=3 runs 72. Decode materializes HC residuals at every loop-mode visit. Prefill uses the materialized HC stack in the existing activation slab. Before every extra pass, save the last core exit. Use the unchanged anchor and this exit for workspace entry. Immediately before each of physical layers 15, 19, 23 and 27 mix the current stack with the same saved exit. Advance token position only after the forward.

## Adapter mathematics

For one token let A be the anchor and S the last core exit, each shaped [4,2048]. RMS and matching reduce only the final dimension, with epsilon 1e-6. Define R(x) = sqrt(mean(x²) + epsilon), match(x,y) = x R(y)/R(x), and N(x,w) = (1+w)x/R(x). Each projection uses its own exported matrix pair.

* Entry normalizes S and A separately, concatenates the flattened normalized S followed by normalized A, and projects 16384 → 128 → 8192. The new stack is A + gs × (match(N(S), A) − A) + gm × match(projection, A).
* Each mixer normalizes the previous exit S, projects 8192 → 128 → 8192, then computes kappa × current + gamma × match(projection, current).
* Gates depend on pass and the configured depth. Use the exported bounded gate values once. Matrix files hold transposed BF16 weights. Normalization offsets and gates are FP32. All four pinned exports have stripped layer LoRAs.

## Engine integration and memory

The GGUF reader and ModelConfig resolve the trunk and NextN layer. GpuModel::load_looped expands visit descriptors before expert placement. Buf and GpuTensor share allocations through Arc. GpuModel::forward and prefill_chunk use physical layer IDs for weight lookup. CpuWorker::scheduled uses logical IDs for mailboxes and physical IDs for expert evaluation. save_state, restore_state, reset and kv_bufs traverse the expanded state list. In-memory parked prefixes belong to the instance. Persistent state and multi-slot inference are explicitly unsupported.

For F16 KV, every full-attention layer costs 2 × context × 2 heads × 256 × 2 bytes. There are 10, 14 or 18 such visits. At 131072 positions the KV payload alone is 2.5, 3.5 or 4.5 GiB. Each core pass adds four QSA pools of 128 FP32 values per four positions (64 MiB at 128K), 12 GDN matrices of 32 × 128 × 128 FP32 and 12 convolution histories of 3 × 8192 FP32. QSA rings, checkpoint copies and CPU mailbox storage are additional. KV and QSA pool sizes scale linearly with context. Verify device allocation and host memory peaks separately.

Adapter device weights use 23,592,960 bytes at T=2 and 23,920,640 at T=3. Fixed projection scratch is 3,162,112 bytes. The two HC snapshots use 2 × max(min(chunk,context),TMAX) × 8192 × 4 bytes. At chunk 4096 these snapshots alone use 256 MiB. T=1 allocates none of these adapter buffers.

## Acceptance sequence

Compare adapter operators to pinned PyTorch on identical inputs, check transitions across single-step and chunked prefill, verify sequence restore, then advance context and performance tests. Release requires the quality and reliability gates in the campaign specification. Allocator headroom, expert residency at 128K, HC numerical drift and parity of the complete quantized model remain empirical questions.

## Extended context on the 12 GiB workstation

The pinned base configuration declares 1,048,576 positions. The measured
T=3 Q8 run at 131,072 slots reported 6,800 MiB for weights and state before
resident expert weights. KV accounts for 2,448 MiB. The 18 QSA pools at
128 FP32 values per four positions account for another 288 MiB. Holding the
prefill chunk and model placement settings fixed gives the following projection.

| Context slots | Input plus 128 requested output tokens | T=3 Q8 KV (MiB) | T=3 QSA pools (MiB) | Projected weights and state before resident experts (MiB) |
|---:|---:|---:|---:|---:|
| 131,072 | 130,944 + 128 | 2,448 | 288 | 6,800 (observed total) |
| 262,144 | 262,016 + 128 | 4,896 | 576 | 9,536 |
| 524,288 | 524,160 + 128 | 9,792 | 1,152 | 15,008 |

The calculation scales only KV and QSA pools. Additional context-dependent
workspace and driver allocations can increase the total. At 262,144 slots,
the T=3 Q8 device trial reported 9,787 MiB for weights and state, 251 MiB
above the projection. Its KV allocation was exactly 4,896 MiB. The
remaining expert budget held 389 of 10,240 experts in 730 MiB, down from
1,979 resident experts at 131,072 slots. The native benchmark completed
one warm-up and three measured requests with 262,016 input tokens. Median
prefill was 629.3 tokens/s and median decode was 33.8 tokens/s. The engine
requested 128 output tokens and did not record actual output length.
[Extended-context measurements](results/extended-56176f45-q8-t3-256k.json)
At 512K the projection exceeds physical VRAM even
with no resident experts under these settings. The 256K trial measures
synthetic throughput. Quality and session reliability at that length remain
unverified. [Primary allocation measurements](benchmarks.md)
