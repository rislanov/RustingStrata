# Known limitations

* The same-GGUF scalar oracle covers the final position of a 39-token input. The 128K T=3 run has exercised prefix reuse, SSE disconnect and slot erase. Multi-depth long-context retrieval, paired quality and sustained stability still require complete runs. [Correctness evidence](correctness.md)
* F16 KV at 128K increases by 1 GiB per extra core pass, before QSA, DeltaNet and temporary buffers. The expert cache receives the remaining budget. Synthetic throughput and sampled process and system memory are available for all three F16 depths. API workloads still require separate measurements. [Benchmark results](benchmarks.md)
* Projection GEMV and explicit HC writes favor traceability. Kernel-launch overhead and its impact on CPU/GPU offloading have not been profiled.
* Loop mode supports four exact exports, single-device CUDA and one sequence slot. Serialized cache and slot files require a future persistent model and adapter identity before use in loop mode.
* The full-model BF16 oracle needs the 33 pinned base shards (113.65 GB on disk) and its separate PyTorch validation environment. The Windows CPU loader was checked against ordinary Transformers on a small model. Full BF16 traces remain pending. Same-GGUF scalar traces are available at all three depths.
