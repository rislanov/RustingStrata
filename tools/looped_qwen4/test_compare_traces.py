"""Regression tests for truncated paired Qwen4 traces."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from compare_traces import boundaries, compare


class TraceValidationTests(unittest.TestCase):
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
