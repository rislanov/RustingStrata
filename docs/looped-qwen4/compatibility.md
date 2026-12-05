# Compatibility

| Configuration | Behavior |
|---|---|
| No loop options | Stock engine, including existing backend and MTP selection |
| Qwen4-35B-A3B, single CUDA device, one slot, pinned sidecar | Experimental Open-Channel v4 path |
| Compact Sushi export | Reads pre-folded bounded gates |
| Full MLX export | Reads explicit bounded gates |
| Other architectures, modified manifests or mismatched depths | Initialization error |
| Loop with MTP, external draft, extra LoRA or multiple devices | Unsupported |
| Loop with multiple sequence slots, disk prompt cache or saved slot files | Unsupported |
| In-memory prefix and multi-turn state | Per loaded instance. Exact 39-token replay and branching verified for all three depths |
| Vulkan, HIP or CPU loop execution | Unsupported |

Chat-template reasoning effort and recurrent depth are independent. Depth is selected when loading the model. Use the first GGUF shard with its sibling present. Start with a short context for correctness checks. Upstream T=1, candidate T=1 and T=2 completed the 130944-input synthetic benchmark at 131072 context with F16 KV. A 1024-context T=3 Q8_0 score test also completed. Capacity and throughput depend on cache format, chunk size and expert residency.
