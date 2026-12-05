"""Capture last-token checkpoints with the local BF16 reference and explicit token IDs."""
import argparse
import hashlib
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
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != "8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe":
        parser.error("unexpected loopedqwen-next revision")
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != (
        "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f"
    ):
        parser.error("expected ckpt_best.safetensors from pinned adapter release")
    ids = json.loads(args.token_ids.read_text())
    if not isinstance(ids, list) or not 0 < len(ids) <= 1024 or not all(
        type(i) is int and i >= 0 for i in ids
    ):
        parser.error("provide a JSON array with 1 to 1024 token IDs")
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen4MoeForConditionalGeneration
    sys.path.insert(0, str(args.checkout / "src"))
    from looped_qwen_next.model import LoopedQwen4Exp
    base = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.base, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    model = LoopedQwen4Exp.from_checkpoint(base, args.checkpoint).eval()
    if (model.loop_cfg.core_start, model.loop_cfg.core_end) != (12, 28):
        parser.error("checkpoint has unexpected core boundaries")
    taps = {}
    visits = {}
    def capture(name, value):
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
            capture(f"{label}_{visits.get(27, 0)}", output)
        return hook
    handles = [model.workspace_entry.register_forward_hook(save_hook("workspace"))]
    handles.extend(module.register_forward_hook(save_hook(f"mixer_{layer}"))
                   for layer, module in model.cross_pass_mixers.items())
    try:
        with torch.inference_mode(), patch.object(model, "_run_single_layer", tapped_layer):
            logits = model(torch.tensor([ids], device="cuda"), num_passes=args.depth)
            capture("logits", logits)
    finally:
        for h in handles:
            h.remove()
    expected = {i: (args.depth if 12 <= i < 28 else 1) for i in range(40)}
    if visits != expected:
        raise RuntimeError(f"unexpected reference visits {visits}")
    save_file(taps, str(args.output), metadata={
        "reference": revision, "depth": str(args.depth), "ids": json.dumps(ids),
        "precision": "BF16 base, FP32 exported last-token activations",
    })


if __name__ == "__main__":
    main()
