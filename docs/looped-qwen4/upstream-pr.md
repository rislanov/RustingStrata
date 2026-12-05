# Draft upstream PR

**Title** Add experimental native Looped-Qwen4-35B-A3B v4 inference on CUDA

This change adds fixed-depth T=2/T=3 inference on the original GGUF with a revision-pinned local adapter. Physical layers share weight allocations. Recurrent visits have separate attention, GDN, convolution, QSA and CPU mailbox state. The default model path stays at T=1.

The native loader verifies the manifest and sidecar content before uploading adapter weights. Both compact and full exports implement v4 delta RMS matching. Loop mode requires a single CUDA device and one slot, and rejects speculative decoding and persistent session files.

Review the [design](design.md) for the schedule and memory accounting, [implementation notes](implementation.md) for reproduction, and [correctness](correctness.md) for the tested operator tolerances. The [benchmark record](benchmarks.md) and [quality evaluation](quality-evaluation.md) distinguish executed runs from outstanding work.

**Review status** Hold submission pending full-model parity, reliability and regression testing, primary-context measurements, and paired task evaluation. This draft describes experimental work.
