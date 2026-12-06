import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

from mapped_reference import mapped_text_model


def small_config(ple_layer):
    return Qwen4MoeTextConfig(
        dtype="bfloat16", hidden_size=64, hc_count=4, hc_lowrank=8, heads_per_ngram=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=256,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_hidden_layers=4, num_experts=4, num_experts_per_tok=2, ngram_vocab_size_base=128,
        vocab_size=256, indexer_budget=16, ple_embed_dim=64, ple_layer_ids=[ple_layer],
        split_ngram_parts=2, layer_types=["linear_attention"] * 3 + ["full_attention"],
        bos_token_id=1, eos_token_id=2,
    )


class MappedReferenceTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("LOOPED_QWEN_REFERENCE"), "requires pinned reference checkout")
    def test_reference_mixer_precedes_core_layer(self):
        checkout = Path(os.environ["LOOPED_QWEN_REFERENCE"])
        self.assertEqual(subprocess.check_output(
            ["git", "-C", checkout, "rev-parse", "HEAD"], text=True
        ).strip(), "8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe")
        self.assertFalse(subprocess.check_output([
            "git", "-C", checkout, "status", "--porcelain", "--untracked-files=all", "--", "src/looped_qwen_next"
        ]))
        with patch.object(sys, "path", [str(checkout / "src"), *sys.path]):
            from looped_qwen_next.model import LoopNextConfig, LoopedQwen4Exp

        torch.manual_seed(42)
        torch.set_num_threads(1)
        cfg = small_config(1)
        base = Qwen4MoeForCausalLM(cfg).to(torch.bfloat16).eval()
        base.model.rotary_emb = type(base.model.rotary_emb)(config=cfg)
        indexer = base.model.layers[3].self_attn.indexer
        indexer.block_topk = indexer.token_budget // indexer.compress_ratio
        loop = LoopNextConfig(core_start=1, core_end=3, mixer_layers=(2,), hidden_size=64,
                              entry_rank=4, mixer_rank=4, lora_rank=0, coda_lora_rank=0,
                              coda_lora_layers=0, mixer_source="core_exit", delta_rms_match=True,
                              grad_checkpoint=False, per_pass_conditioning=False)
        projections = ("gate_up_proj", "down_proj")
        original_experts = [[getattr(layer.mlp.experts, key) for key in projections]
                            for layer in base.model.layers]
        model = LoopedQwen4Exp(base, loop).eval()
        for layer, original in zip(model.text_model.layers, original_experts):
            for key, weight in zip(projections, original):
                self.assertEqual(getattr(layer.mlp.experts, key).data_ptr(), weight.data_ptr())
        visits = []
        run = model._run_single_layer

        def trace(layer, *args, **kwargs):
            visits.append(list(base.model.layers).index(layer))
            return run(layer, *args, **kwargs)

        ids = torch.tensor([[10, 15, 22, 45, 18, 59, 101, 93]])
        with model.cross_pass_mixers["2"].register_forward_hook(lambda *_: visits.append("mix")), \
                torch.inference_mode(), patch.object(model, "_run_single_layer", trace):
            for depth in (1, 2, 3):
                with self.subTest(depth=depth):
                    visits.clear()
                    self.assertTrue(torch.isfinite(model(ids, num_passes=depth)).all())
                    self.assertEqual(visits, [0, 1, 2] + [1, "mix", 2] * (depth - 1) + [3])

    def test_text_logits_and_sharded_ple_rows(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cfg = small_config(2)
        original = Qwen4MoeForCausalLM(cfg).to(torch.bfloat16).eval()
        original.model.rotary_emb = type(original.model.rotary_emb)(config=cfg)
        weights = {}
        embedding = original.model.layers[1].ple.ple_embedding
        embedding.layer_multipliers[0] += 2
        for name, buffer in embedding.named_buffers(recurse=False):
            weights[f"model.language_model.layers.1.ple.ple_embedding.{name}"] = buffer
        for name, tensor in original.named_parameters():
            key = "model.language_model." + name[6:] if name.startswith("model.") else name
            if key.endswith("ngram_embedding.weight"):
                prefix = key.removesuffix(".weight")
                for i, chunk in enumerate(tensor.detach().chunk(2)):
                    weights[f"{prefix}.shard_{i}.weight"] = chunk.clone()
            else:
                weights[key] = tensor.detach()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({"text_config": cfg.to_dict()}))
            filename = "weights.safetensors"
            save_file(weights, root / filename)
            (root / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": dict.fromkeys(weights, filename)}))
            mapped = mapped_text_model(root)
            torch.testing.assert_close(mapped.model.layers[1].ple.ple_embedding.layer_multipliers,
                                       embedding.layer_multipliers, atol=0, rtol=0)
            ids = torch.tensor([[10, 15, 22, 45, 18, 59, 101, 93]])
            with torch.inference_mode():
                expected = original(ids, use_cache=False).logits
                actual = mapped(ids, use_cache=False).logits
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                table = original.model.layers[1].ple.ple_embedding.ngram_embedding
                indices = torch.tensor([0, table.num_embeddings - 1, table.num_embeddings // 2, 0])
                gather = mapped.model.layers[1].ple.ple_embedding.ngram_embedding
                torch.testing.assert_close(gather(indices), table(indices), atol=0, rtol=0)
            # Windows retains mappings while parameters or buffers refer to the file.
            del mapped, gather
            gc.collect()


if __name__ == "__main__":
    unittest.main()
