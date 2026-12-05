# Known limitations

* Full-model numerical parity, cancellation, streaming, long-context retrieval and the two-hour session require runtime evidence. Operator parity establishes only the workspace entry and mixer calculations.
* F16 KV at 128K increases by 1 GiB per extra core pass, before QSA, DeltaNet and temporary buffers. The expert cache receives the remaining budget. Synthetic throughput and sampled process and system memory are available for all three F16 depths. API workloads still require separate measurements. [Benchmark results](benchmarks.md)
* Projection GEMV and explicit HC writes favor traceability. Kernel-launch overhead and its impact on CPU/GPU offloading have not been profiled.
* Loop mode supports four exact exports, single-device CUDA and one sequence slot. Serialized cache and slot files require a future persistent model and adapter identity before use in loop mode.
* The full-model BF16 oracle needs the 33 pinned base shards (113.65 GB on disk) and its separate PyTorch validation environment. The Windows CPU loader was checked against ordinary Transformers on a small model. Full BF16 traces and the same-GGUF scalar comparisons remain pending.
