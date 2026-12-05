# Draft upstream PR

**Title** Add experimental native Looped-Qwen4-35B-A3B v4 inference on CUDA

This change adds fixed-depth T=2/T=3 inference on the original GGUF with a revision-pinned local adapter. Physical layers share weight allocations. Recurrent visits have separate attention, GDN, convolution, QSA and CPU mailbox state. The default model path stays at T=1.

The native loader verifies the manifest and sidecar content before uploading adapter weights. Both compact and full exports implement v4 delta RMS matching. Loop mode requires a single CUDA device and one slot, and rejects speculative decoding and persistent session files.

Review the [design](design.md) for the schedule and memory accounting, [implementation notes](implementation.md) for reproduction, and [correctness](correctness.md) for the tested operator tolerances. The [benchmark record](benchmarks.md) and [quality evaluation](quality-evaluation.md) distinguish executed runs from outstanding work.

On a Windows RTX 4070 Ti with 12 GB of VRAM, all three depths completed the synthetic 130,944-token prefill with F16 KV, six CPU threads and MTP disabled. Across three measured runs, median decode rates were 81.2 tokens/s for upstream T=1, 80.9 for candidate T=1, 55.1 for T=2 and 40.6 for T=3. The bench output does not record how many tokens were emitted before EOS. [Measurements and run metadata](benchmarks.md)

At the same context and depth T=3, Q8_0 KV reduced cache allocation from 4,608 to 2,448 MiB and raised median decode throughput from 40.6 to 48.6 tokens/s. The paired quality evaluation is still in progress. [Benchmark record](benchmarks.md)

**Review status** Hold submission. The 127-minute T=3 F16 run completed 21 cycles with successful prefix reuse, streaming cancellation and resets. It missed the expected repeated tool call in 14 cycles and the recall marker in two. One of five long generations ended below the required length. These failures leave the reliability gate open. The full BF16 reference comparison and paired quality evaluation are also outstanding. [Stability results](results/stability-t3-f16.json) · [Known limitations](known-limitations.md)
