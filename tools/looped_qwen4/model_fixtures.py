"""Capture last-token checkpoints with the local BF16 reference and explicit token IDs."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "base", "checkpoint", "token-ids", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--depth", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    ids = json.loads(args.token_ids.read_text())
    if not isinstance(ids, list) or not 0 < len(ids) <= 1024 or not all(
        type(i) is int and 0 <= i < 248320 for i in ids
    ):
        parser.error("provide a JSON array with 1 to 1024 token IDs in [0, 248320)")
    revision = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != "8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe":
        parser.error("unexpected loopedqwen-next revision")
    modified = subprocess.check_output(
        ["git", "-C", str(args.checkout), "status", "--porcelain", "--untracked-files=all",
         "--", "src/looped_qwen_next"], text=True
    )
    if modified:
        parser.error("reference Python sources differ from the pinned checkout")
    base_manifest = json.loads(Path(__file__).with_name("reference_shards.json").read_text())
    checks = {
        args.checkpoint: "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f",
        args.checkpoint.with_suffix(".json"): "a17cbf4c04aecccf315464d60720276f9b1759c5372fbf0a3e8f586b00433c44",
        args.base / "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
        args.base / "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    }
    checks.update({args.base / name: digest for name, digest in base_manifest["sha256"].items()})
    for path, digest in checks.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                parser.error(f"unexpected reference file: {path}")
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen4MoeForConditionalGeneration
    sys.path.insert(0, str(args.checkout / "src"))
    from looped_qwen_next.model import LoopedQwen4Exp
    if args.device == "cpu":
        from mapped_reference import mapped_text_model
        base = mapped_text_model(args.base)
        trunk = base.model
    else:
        base = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.base, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16
        ).to(args.device).eval()
        trunk = base.model.language_model
    # Transformers 5.26 expresses the QSA budget in tokens. The pinned reference
    # consumes the corresponding number of whole compression groups.
    for layer in trunk.layers:
        if hasattr(layer, "self_attn"):
            indexer = layer.self_attn.indexer
            blocks, remainder = divmod(indexer.token_budget, indexer.compress_ratio)
            if remainder or blocks != 512 or getattr(indexer, "block_topk", blocks) != blocks:
                parser.error("incompatible Qwen4 QSA compression or token budget")
            indexer.block_topk = blocks
    model = LoopedQwen4Exp.from_checkpoint(base, args.checkpoint).eval()
    if (model.loop_cfg.core_start, model.loop_cfg.core_end) != (12, 28):
        parser.error("checkpoint has unexpected core boundaries")
    taps = {}
    visits = {}
    def capture(name, value):
        if name in taps:
            raise RuntimeError(f"duplicate reference trace boundary {name}")
        taps[name] = value[0, -1].detach().float().cpu().contiguous().clone()
    layer_ids = {id(layer): i for i, layer in enumerate(model.text_model.layers)}
    run_layer = model._run_single_layer
    def tapped_layer(layer, stream_h, *values, **kwargs):
        physical = layer_ids[id(layer)]
        count = visits.get(physical, 0)
        visits[physical] = count + 1
        if physical == 12:
            capture(f"core_entry_{count}", stream_h)
        result = run_layer(layer, stream_h, *values, **kwargs)
        if physical == 11:
            capture("prelude_exit", result)
        elif physical == 27:
            capture(f"core_exit_{count}", result)
        elif physical == 39:
            capture("coda_exit", result)
        return result
    def save_hook(label):
        def hook(module, inputs, output):
            if label.startswith("mixer_"):
                layer = label.removeprefix("mixer_")
                capture(f"mixer_input_{layer}_{visits.get(27, 0)}", inputs[0])
            capture(f"{label}_{visits.get(27, 0)}", output)
        return hook
    handles = [model.workspace_entry.register_forward_hook(save_hook("workspace"))]
    handles.extend(module.register_forward_hook(save_hook(f"mixer_{layer}"))
                   for layer, module in model.cross_pass_mixers.items())
    try:
        with torch.inference_mode(), patch.object(model, "_run_single_layer", tapped_layer):
            logits = model(torch.tensor([ids], device=args.device), num_passes=args.depth)
            capture("logits", logits)
    finally:
        for h in handles:
            h.remove()
    expected = {i: (args.depth if 12 <= i < 28 else 1) for i in range(40)}
    if visits != expected:
        raise RuntimeError(f"unexpected reference visits {visits}")
    from compare_traces import boundaries
    expected_taps = set(boundaries(args.depth))
    if set(taps) != expected_taps:
        raise RuntimeError(f"reference trace boundaries differ: missing={expected_taps - set(taps)}, "
                           f"unexpected={set(taps) - expected_taps}")
    for name, tensor in taps.items():
        elements = 248320 if name == "logits" else 8192
        if tensor.numel() != elements or not torch.isfinite(tensor).all():
            raise RuntimeError(f"invalid reference trace tensor {name}")
    save_file(taps, str(args.output), metadata={
        "reference": revision, "depth": str(args.depth), "ids": json.dumps(ids),
        "precision": "BF16 base, FP32 exported last-token activations",
        "base_revision": base_manifest["revision"], "device": args.device,
        "adapter_sha256": checks[args.checkpoint],
        "torch_num_threads": str(torch.get_num_threads()),
        "torch_num_interop_threads": str(torch.get_num_interop_threads()),
        "safetensors": importlib.metadata.version("safetensors"),
        "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
    })


if __name__ == "__main__":
    main()
