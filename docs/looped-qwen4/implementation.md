# Running the experimental CUDA path

Download the four local bundles at their pinned revision. The server loads only the directory explicitly supplied.

```powershell
hf download sliderforthewin/Looped-Qwen4-35B-A3B --revision 7b08957d6bf36562a825e3c248285c37f6c361b6 --include "sushi/default_t*/*" "mlx/default_t*/*" --local-dir adapters
cargo build --release --locked
$gguf = 'C:\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
target/release/rustingstrata serve --model $gguf --gpu --backend cuda --parallel 1 --mtp 0 --threads 6 --ctx 4096 --kv f16 --loop-adapter adapters/sushi/default_t2 --loop-depth 2
```

For T=3, stop the T=2 process and use the matching T=3 bundle.

```powershell
target/release/rustingstrata serve --model $gguf --gpu --backend cuda --parallel 1 --mtp 0 --threads 6 --ctx 4096 --kv f16 --loop-adapter adapters/mlx/default_t3 --loop-depth 3
```

For a 131,072-token context on the RTX 4070 Ti, the following configuration
uses the compact T=3 sidecar and Q8_0 KV. The cache takes 2,448 MiB versus
4,608 MiB with F16 KV. The GGUF weights retain their original quantization.
The measured speed and expert residency are in the [benchmark record](benchmarks.md).

```powershell
target/release/rustingstrata serve --model $gguf --gpu --backend cuda --parallel 1 --mtp 0 --threads 6 --ctx 131072 --chunk 4096 --vram-margin 512 --arena --prefill-cpu --kv q8 --loop-adapter adapters/sushi/default_t3 --loop-depth 3
```

For T=1 omit both loop options. Both GGUF shards belong in one directory. Depth defaults to the selected bundle. The loader pins the exact manifest bytes, tensor bytes and depth. Editing JSON or replacing only the tensor file invalidates the bundle. The Rust runtime reads local data and does all adapter computation on CUDA. The Python fixture generator is a development tool.

| Bundle | Safetensors SHA-256 |
|---|---|
| sushi/default_t2 | 9d3f5f4bebcf73b7429e193bd918d6ac2b240b38d4f402e7a1d9c17273e82dd6 |
| sushi/default_t3 | c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc |
| mlx/default_t2 | 28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee |
| mlx/default_t3 | 524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a |
