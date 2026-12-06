"""Load the pinned text trunk for read-only CPU validation with file-backed weights."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM


class ShardedEmbedding(nn.Module):
    """Gather rows from the same numeric-order concatenation as Transformers."""

    def __init__(self, shards, shape):
        super().__init__()
        self.shards = shards
        if any(s.ndim != 2 or s.shape[1] != shape[1] for s in shards):
            raise ValueError("inconsistent PLE shard widths")
        self.ends = torch.tensor([s.shape[0] for s in shards]).cumsum(0)
        if self.ends[-1].item() != shape[0]:
            raise ValueError("inconsistent PLE row count")
        # The parent embedding asks for weight.device when placing its indices.
        self.register_buffer("weight", shards[0].new_empty(0), persistent=False)

    def forward(self, ids):
        flat = ids.flatten()
        if torch.any((flat < 0) | (flat >= self.ends[-1])):
            raise IndexError("PLE row outside vocabulary")
        groups = torch.bucketize(flat, self.ends, right=True)
        result = self.shards[0].new_empty((flat.numel(), self.shards[0].shape[1]))
        for group in groups.unique().tolist():
            mask = groups == group
            offset = self.ends[group - 1].item() if group else 0
            result[mask] = self.shards[group][flat[mask] - offset]
        return result.view(*ids.shape, result.shape[-1])


def mapped_text_model(base_dir: Path):
    """Call only after authenticating the local shards. All mapped parameters are frozen."""
    config = Qwen4MoeTextConfig(**json.loads((base_dir / "config.json").read_text())["text_config"])
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    mappings = {}

    def weight(name):
        file = base_dir / index[name]
        if file not in mappings:
            with file.open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                if not 0 < length <= 10 * 1024**2:
                    raise ValueError(f"invalid header length in {file.name}")
                header = json.loads(stream.read(length))
            mappings[file] = (np.memmap(file, mode="r", dtype=np.uint8), 8 + length, header)
        mapped, offset, header = mappings[file]
        info = header[name]
        start, end = info["data_offsets"]
        dtype, native = {"BF16": ("<u2", torch.bfloat16), "F32": ("<f4", torch.float32),
                         "I64": ("<i8", torch.int64)}[info["dtype"]]
        array = mapped[offset + start:offset + end].view(dtype).reshape(info["shape"])
        return torch.from_numpy(array).view(native)

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    for name, param in list(model.named_parameters()):
        if name.endswith(".ngram_embedding.weight"):
            continue
        key = "model.language_model." + name[6:] if name.startswith("model.") else name
        value = weight(key)
        if value.shape != param.shape:
            raise ValueError(f"incorrect dimensions for {key}")
        module, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(module), attr, nn.Parameter(value, requires_grad=False))
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    for i, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        old = layer.ple.ple_embedding
        prefix = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"
        parts = [weight(f"{prefix}.shard_{j}.weight") for j in range(config.split_ngram_parts)]
        table = ShardedEmbedding(parts, old.ngram_embedding.weight.shape)
        # Construct the official module, then restore its serialized hash buffers.
        with patch.object(nn, "Embedding", return_value=table):
            new = type(old)(config, config.ple_embed_dim, i, old.ple_layer_index)
        for name, buffer in new.named_buffers(recurse=False):
            key = f"model.language_model.layers.{i}.ple.ple_embedding.{name}"
            value = weight(key)
            if value.shape != buffer.shape or value.dtype != buffer.dtype:
                raise ValueError(f"incompatible PLE buffer {key}")
            setattr(new, name, value)
        layer.ple.ple_embedding = new
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("uninitialized reference state")
    return model.eval()
