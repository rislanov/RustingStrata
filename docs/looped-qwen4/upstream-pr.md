# Draft upstream PR

**Title** Add experimental native Looped-Qwen4-35B-A3B v4 inference on CUDA

This change adds fixed-depth T=2/T=3 inference on the original GGUF with a revision-pinned local adapter. Physical layers share weight allocations. Recurrent visits have separate attention, GDN, convolution, QSA and CPU mailbox state. The default model path stays at T=1.

The native loader verifies the manifest and sidecar content before uploading adapter weights. Both compact and full exports implement v4 delta RMS matching. Loop mode requires a single CUDA device and one slot, and rejects speculative decoding and persistent session files.

Review the [design](design.md) for the schedule and memory accounting, [implementation notes](implementation.md) for reproduction, and [correctness](correctness.md) for the tested operator tolerances. The [benchmark record](benchmarks.md) and [quality evaluation](quality-evaluation.md) distinguish executed runs from outstanding work.

On a Windows RTX 4070 Ti with 12 GB of VRAM, all three depths completed the synthetic 130,944-token prefill with F16 KV, six CPU threads and MTP disabled. Across three measured runs, median decode rates were 81.2 tokens/s for upstream T=1, 80.9 for candidate T=1, 55.1 for T=2 and 40.6 for T=3. The bench output does not record how many tokens were emitted before EOS. [Measurements and run metadata](benchmarks.md)

**Review status** Hold submission pending full-model numerical comparison, streaming and cancellation validation, the two-hour stability test, regression testing and paired quality evaluation.
