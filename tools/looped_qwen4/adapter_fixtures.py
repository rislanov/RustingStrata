"""Generate local FP32 adapter-op fixtures using the pinned training implementation.

Run on CPU. Pass --adapter pointing at mlx/default_t2 or mlx/default_t3.
The corresponding compact export uses the same expected outputs.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

REFERENCE_SHA256 = "0e684c8188b7e002d868d2e9c3ab823f1b6cda178cbcb4f101a7ded8d8060e7b"


def reference_module(checkout):
    source = checkout / "src/looped_qwen_next/loop_math.py"
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != REFERENCE_SHA256:
        raise ValueError("use loopedqwen-next commit 8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe")
    spec = importlib.util.spec_from_file_location("loop_math_reference", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def trained_ops(checkout, adapter):
    ref = reference_module(checkout)
    manifest = (adapter / "loop_adapter_mlx.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() not in {
        "1a1b2dd98be781d75f17925f34158923ceb97c9800d9db93b2c017391a99465d",
        "d36b1297fc699a221ba3269c023b03183d043be8967cba5bbca935e00ff31efe",
    }:
        raise ValueError("expected the pinned full MLX manifest at adapter revision 7b08957d")
    meta = json.loads(manifest)
    if meta["sushi_compat"] or not meta["delta_rms_match"]:
        raise ValueError("the fixture oracle needs raw gates from the full mlx v4 bundle")
    path = adapter / "loop_adapter_mlx.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("sidecar checksum mismatch")
    weights = load_file(path, device="cpu")
    modules = {}
    for p in range(1, meta["num_passes"]):
        entry = ref.FourStreamWorkspaceEntry(4, 2048, per_pass_conditioning=False, delta_rms_match=True)
        entry.norm_s.weight.copy_(weights["workspace_entry.norm_s.weight"])
        entry.norm_a.weight.copy_(weights["workspace_entry.norm_a.weight"])
        entry.entry_a.copy_(weights["workspace_entry.entry_a_t"].T)
        entry.entry_b.copy_(weights["workspace_entry.entry_b_t"].T)
        prefix = f"pass.{p}.workspace_entry"
        entry.g_state_base.copy_(weights[prefix + ".gs_tanh"].atanh())
        entry.g_mix_base.copy_(weights[prefix + ".gm"])
        modules[p, -1] = entry.eval()
        for layer in meta["mixer_layers"]:
            prefix = f"mixer.{layer}"
            m = ref.GroupedCrossPassMixer(4, 2048, per_pass_conditioning=False, delta_rms_match=True)
            m.norm.weight.copy_(weights[prefix + ".norm.weight"])
            m.mix_a.copy_(weights[prefix + ".mix_a_t"].T)
            m.mix_b.copy_(weights[prefix + ".mix_b_t"].T)
            gates = f"pass.{p}.{prefix}."
            m.gamma.copy_(weights[gates + "gamma"])
            m.delta_kappa.copy_(weights[gates + "one_plus_dkappa"] - 1)
            modules[p, layer] = m.eval()
    return meta, modules


@torch.inference_mode()
def generate(checkout, adapter, output, native_trace=None):
    meta, modules = trained_ops(checkout, adapter)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(37271)
    # Exercise multiple GEMV launches and both sides of a workspace tile boundary.
    rows = 33
    def sample():
        x = torch.randn(rows, 4, 2048, generator=rng)
        x[0] = 0
        x *= torch.tensor([0.01, 1.0, 0.1, 4.0]).view(1, 4, 1)
        return x.flatten(1)
    def save(name, tensor):
        tensor.contiguous().numpy().astype("<f4").tofile(output / (name + ".f32"))
    comparisons = []
    def traced(name):
        a = np.fromfile(native_trace / (name + ".f32"), dtype="<f4")
        if a.size != 8192 or not np.isfinite(a).all():
            raise ValueError(f"invalid native {name}")
        return torch.from_numpy(a).reshape(1, 8192)
    def output_op(name, reference, tap):
        save(name, reference)
        if native_trace:
            actual = traced(tap)
            gap = (reference - actual).abs()
            passed = torch.isclose(actual, reference, atol=1e-5, rtol=1e-4).all().item()
            comparisons.append(dict(tap=tap, max_absolute=gap.max().item(), passed=passed))
    if native_trace:
        run = json.loads((native_trace / "metadata.json").read_text())
        if run["depth"] != meta["num_passes"]:
            raise ValueError("trace and trained depth differ")
        anchor = traced("prelude_exit")
    else:
        anchor, prev, current = sample(), sample(), sample()
        save("anchor", anchor)
        save("previous", prev)
        save("current", current)
    for p in range(1, meta["num_passes"]):
        if native_trace:
            prev = traced(f"core_exit_{p-1}")
        output_op(f"p{p}_entry", modules[p, -1](anchor, prev), f"workspace_{p}")
        for layer in meta["mixer_layers"]:
            if native_trace:
                current = traced(f"mixer_input_{layer}_{p}")
            output_op(f"p{p}_m{layer}", modules[p, layer](current, prev), f"mixer_{layer}_{p}")
    if native_trace:
        report = {"depth": run["depth"], "ids": run["ids"], "adapter_sha256": meta["sha256"],
                  "reference_source_sha256": REFERENCE_SHA256, "comparisons": comparisons}
        (output / "comparisons.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        if not all(row["passed"] for row in comparisons):
            raise ValueError("native adapter output diverged on full-model inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["checkout", "adapter", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native-trace", type=Path, help="Use measured last-token activations from export_loop_trace")
    args = parser.parse_args()
    generate(args.checkout, args.adapter, args.output, args.native_trace)
