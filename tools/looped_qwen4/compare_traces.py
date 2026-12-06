"""Compare last-token Rust and PyTorch traces from identical token IDs and depth."""
import argparse
from contextlib import contextmanager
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


def expected_elements(name):
    return 248320 if name == "logits" else 8192


def probabilities(logits):
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def read_raw(directory, name):
    path = directory / (name + ".f32")
    if path.stat().st_size != 4 * expected_elements(name):
        raise ValueError(f"{name}: invalid shape in {path}")
    return np.fromfile(path, dtype="<f4")


@contextmanager
def open_reference(reference):
    if reference.is_dir():
        meta = json.loads((reference / "metadata.json").read_text())
        names = {p.stem for p in reference.glob("*.f32")}
        yield meta, names, lambda name: read_raw(reference, name)
    else:
        with safe_open(reference, framework="numpy") as source:
            meta = dict(source.metadata())
            meta["ids"] = json.loads(meta["ids"])
            yield meta, set(source.keys()), source.get_tensor


def compare(reference, candidate):
    run = json.loads((candidate / "metadata.json").read_text())
    rows = []
    with open_reference(reference) as (meta, reference_names, read_tensor):
        depth = int(meta["depth"])
        names = list(boundaries(depth))
        if depth not in (1, 2, 3) or run["depth"] != depth or run["ids"] != meta["ids"]:
            raise ValueError("incompatible depth or input token IDs")
        if reference_names != set(names) or {p.stem for p in candidate.glob("*.f32")} != set(names):
            raise ValueError("trace boundary set differs from the execution schedule")
        for name in names:
            values = read_tensor(name)
            if values.dtype != np.dtype("<f4"):
                raise ValueError(f"{name}: expected FP32 reference trace, got {values.dtype}")
            ref = values.ravel().astype(np.float64)
            got = read_raw(candidate, name).astype(np.float64)
            if ref.size != expected_elements(name) or ref.shape != got.shape or not (np.isfinite(ref).all() and np.isfinite(got).all()):
                raise ValueError(f"{name}: invalid shape or non-finite values")
            diff = got - ref
            product = np.linalg.norm(ref) * np.linalg.norm(got)
            row = dict(name=name, elements=int(ref.size), max_absolute=float(np.max(abs(diff))),
                       rmse=float(np.sqrt(np.mean(diff**2))),
                       cosine=float(np.dot(ref, got) / product) if product else None)
            if name == "logits":
                row["reference_top5"] = np.argsort(-ref, kind="stable")[:5].tolist()
                row["candidate_top5"] = np.argsort(-got, kind="stable")[:5].tolist()
                ref_probs = probabilities(ref)
                got_probs = probabilities(got)
                row["reference_top5_probabilities"] = ref_probs[row["reference_top5"]].tolist()
                row["candidate_top5_probabilities"] = got_probs[row["candidate_top5"]].tolist()
                row["total_variation_distance"] = float(0.5 * np.abs(ref_probs - got_probs).sum())
            rows.append(row)
    return dict(depth=depth, reference_metadata=meta, candidate_metadata=run, boundaries=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
