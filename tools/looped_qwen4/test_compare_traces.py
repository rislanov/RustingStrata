"""Regression tests for malformed paired Qwen4 traces."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from compare_traces import boundaries, compare, read_raw


class TraceValidationTests(unittest.TestCase):
    def test_one_nonfinite_value_in_either_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / "metadata.json").write_text(json.dumps({"depth": 2, "ids": [42]}))
            tensors = {
                name: np.zeros(248320 if name == "logits" else 8192, dtype="<f4")
                for name in boundaries(2)
            }
            for name, values in tensors.items():
                values.tofile(raw / (name + ".f32"))
            name = "mixer_27_1"
            packed = raw / "reference.safetensors"
            for side, value in (("reference", np.nan), ("candidate", np.inf)):
                with self.subTest(side=side):
                    tensors[name][-1] = value if side == "reference" else 0
                    save_file(tensors, packed, metadata={"depth": "2", "ids": "[42]"})
                    if side == "candidate":
                        tensors[name][-1] = value
                        tensors[name].tofile(raw / (name + ".f32"))
                    with self.assertRaisesRegex(ValueError, name + ": .*non-finite"):
                        compare(packed, raw)

    def test_integer_reference_with_valid_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / "metadata.json").write_text(json.dumps({"depth": 1, "ids": [42]}))
            tensors = {}
            for name in boundaries(1):
                values = np.zeros(248320 if name == "logits" else 8192, dtype="<f4")
                values.tofile(raw / (name + ".f32"))
                tensors[name] = values
            tensors["logits"] = tensors["logits"].astype(np.int32)
            packed = raw / "reference.safetensors"
            save_file(tensors, packed, metadata={"depth": "1", "ids": "[42]"})
            with self.assertRaisesRegex(ValueError, "logits: expected FP32"):
                compare(packed, raw)

    def test_partial_float_at_end(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            for extra in (1, 2, 3):
                (raw / "prelude_exit.f32").write_bytes(bytes(8192 * 4 + extra))
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "invalid shape"):
                    read_raw(raw, "prelude_exit")

    def test_matching_truncation_is_rejected(self):
        for name in ("prelude_exit", "logits"):
            with tempfile.TemporaryDirectory() as directory:
                raw = Path(directory)
                metadata = {"depth": 1, "ids": [42]}
                (raw / "metadata.json").write_text(json.dumps(metadata))
                tensors = {}
                for boundary in boundaries(1):
                    size = 248320 if boundary == "logits" else 8192
                    tensors[boundary] = np.zeros(size - int(boundary == name), dtype="<f4")
                    tensors[boundary].tofile(raw / (boundary + ".f32"))
                packed = raw / "reference.safetensors"
                save_file(tensors, packed, metadata={"depth": "1", "ids": "[42]"})
                for reference in (raw, packed):
                    with self.subTest(boundary=name, reference=reference.name):
                        with self.assertRaisesRegex(ValueError, name + ": invalid shape"):
                            compare(reference, raw)


if __name__ == "__main__":
    unittest.main()
