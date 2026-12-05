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
| In-memory prefix and multi-turn state | Per loaded instance; full-model replay requires validation |
| Vulkan, HIP or CPU loop execution | Unsupported |

Chat-template reasoning effort and recurrent depth are independent. Depth is selected when loading the model. Use the first GGUF shard with its sibling present. Start with a short context for correctness checks. The available evidence does not establish a supported maximum context.
