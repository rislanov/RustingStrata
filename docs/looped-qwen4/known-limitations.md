# Known limitations

* Full-model numerical parity, cancellation, streaming, long-context retrieval and the two-hour session require runtime evidence. Operator parity establishes only the workspace entry and mixer calculations.
* F16 KV at 128K increases by 1 GiB per extra core pass, before QSA, DeltaNet and temporary buffers. The expert cache receives the remaining budget. Actual throughput, paging, and peak memory must be measured together.
* Projection GEMV and explicit HC writes favor traceability. Kernel-launch overhead and its impact on CPU/GPU offloading have not been profiled.
* Loop mode supports four exact exports, single-device CUDA and one sequence slot. Serialized cache and slot files require a future persistent model and adapter identity before use in loop mode.
* The full-model BF16 oracle requires a different reference environment. The Windows workstation validation uses UD-Q4_K_M. Cross-precision token equality is an insufficient correctness criterion.
