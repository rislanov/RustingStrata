"""Run the pinned PyTorch loop operations for the scalar GGUF trace test."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from adapter_fixtures import trained_ops


@torch.inference_mode()
def serve(checkout, adapter, depth):
    torch.set_num_threads(1)
    meta, ops = trained_ops(checkout, adapter)
    if depth != meta["num_passes"]:
        raise ValueError("oracle sidecar depth mismatch")
    pipe = sys.stdin.buffer
    while line := pipe.readline():
        p, layer, rows = map(int, line.split())
        if not 1 <= rows <= 1024:
            raise ValueError("invalid trace row count")
        def read_rows():
            raw = pipe.read(rows * 8192 * 4)
            return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(rows, 8192))
        result = ops[p, layer](read_rows(), read_rows())
        sys.stdout.buffer.write(result.contiguous().numpy().astype("<f4").tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("depth", type=int, choices=(2, 3))
    args = parser.parse_args()
    serve(args.checkout, args.adapter, args.depth)
