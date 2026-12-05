import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_humaneval as scorer


class ScoreTests(unittest.TestCase):
    def test_isolation_and_scored_source_check(self):
        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                dataset = work / "tasks.gz"
                dataset.write_bytes(gzip.compress(b"{}\n"))
                samples = work / "T3.jsonl"
                row = {"task_id": "HumanEval/0", "solution": "def f(): return 1"}
                samples.write_text(json.dumps(row) + "\n", encoding="utf-8")

                def container(args, check):
                    self.assertTrue(check)
                    self.assertEqual(args[args.index("--network") + 1], "none")
                    self.assertIn("--read-only", args)
                    mounts = [args[i+1] for i, arg in enumerate(args) if arg == "--mount"]
                    self.assertTrue(any(m.endswith("target=/submissions.jsonl,readonly") for m in mounts))
                    self.assertTrue(any(m.endswith("target=/dataset.jsonl,readonly") for m in mounts))
                    dest = next(m for m in mounts if m.endswith("target=/results"))
                    out = Path(dest.removeprefix("type=bind,source=").removesuffix(",target=/results"))
                    scored = dict(row, base_status="pass", plus_status="pass")
                    if changed:
                        scored["solution"] = "def another(): pass"
                    (out / "scored.json").write_text(json.dumps({"hash": "fe585eb4df8c88d844eeb463ea4d0302",
                                                             "eval": {row["task_id"]: [scored]}}), encoding="utf-8")

                with patch.object(scorer.paired_eval, "load_tasks", return_value=[row]), patch.object(scorer.subprocess, "run", container):
                    if changed:
                        with self.assertRaisesRegex(ValueError, "original submission"):
                            scorer.score("sha256:"+"a"*64, dataset, samples)
                        self.assertFalse((work / "T3.eval_results.json").exists())
                    else:
                        scorer.score("sha256:"+"a"*64, dataset, samples)
                        self.assertEqual(json.loads((work/"T3.scoring.json").read_bytes())["docker_network"], "none")


if __name__ == "__main__":
    unittest.main()
