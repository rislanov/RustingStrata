"""Compare last-token Rust and PyTorch traces from identical token IDs and depth."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def boundaries(depth):
    yield "prelude_exit"
    for p in range(depth):
        if p:
            yield f"workspace_{p}"
        yield f"core_entry_{p}"
        if p:
            for layer in (15, 19, 23, 27):
                yield f"mixer_input_{layer}_{p}"
                yield f"mixer_{layer}_{p}"
        yield f"core_exit_{p}"
    yield "coda_exit"
    yield "logits"


def compare(reference, candidate):
    run = json.loads((candidate / "metadata.json").read_text())
    rows = []
    with safe_open(reference, framework="numpy") as source:
        meta = source.metadata()
        depth = int(meta["depth"])
        names = list(boundaries(depth))
        if depth not in (1, 2, 3) or run["depth"] != depth or run["ids"] != json.loads(meta["ids"]):
            raise ValueError("incompatible depth or input token IDs")
        if set(source.keys()) != set(names) or {p.stem for p in candidate.glob("*.f32")} != set(names):
            raise ValueError("trace boundary set differs from the execution schedule")
        for name in names:
            ref = source.get_tensor(name).ravel().astype(np.float64)
            got = np.fromfile(candidate / (name + ".f32"), dtype="<f4").astype(np.float64)
            if ref.size == 0 or ref.shape != got.shape or not (np.isfinite(ref).all() and np.isfinite(got).all()):
                raise ValueError(f"{name}: invalid shape or non-finite values")
            diff = got - ref
            product = np.linalg.norm(ref) * np.linalg.norm(got)
            row = dict(name=name, elements=int(ref.size), max_absolute=float(np.max(abs(diff))),
                       rmse=float(np.sqrt(np.mean(diff**2))),
                       cosine=float(np.dot(ref, got) / product) if product else None)
            if name == "logits":
                row["reference_top5"] = np.argsort(-ref, kind="stable")[:5].tolist()
                row["candidate_top5"] = np.argsort(-got, kind="stable")[:5].tolist()
            rows.append(row)
    return dict(depth=depth, reference_metadata=meta, candidate_metadata=run, boundaries=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
