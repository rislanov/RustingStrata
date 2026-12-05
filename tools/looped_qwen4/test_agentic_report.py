import json
from pathlib import Path
import tempfile
import unittest

import agentic_eval as suite
import agentic_report as paired


class AgenticReportTests(unittest.TestCase):
    def test_paired_cost_and_runtime_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            tasks = suite.tasks()
            manifest = {"suite_sha256": suite.digest(json.dumps(tasks, sort_keys=True)), "kv": "f16",
                        "engine_revision": "e", "engine_sha256": "h", "model_revision": "m", "model_sha256": "gguf",
                        "chat_template_sha256": "tpl", "model_name": "qwen4", "max_tokens": 1024,
                        "max_tool_turns": 20, "temperature": 0, "top_p": 1,
                        "system_sha256": suite.digest(suite.SYSTEM), "tools_sha256": suite.digest(json.dumps(suite.TOOLS, sort_keys=True))}
            for mode in ("T1", "T2", "T3"):
                adapter = mode if mode != "T1" else None
                (d/f"{mode}.agentic.manifest.json").write_text(json.dumps(dict(manifest, mode=mode, adapter_revision=adapter, adapter_sha256=adapter)))
                with (d/f"{mode}.agentic.jsonl").open("w") as out:
                    for i, t in enumerate(tasks):
                        passed = mode != "T1" or i != 0
                        r = {"task_id": t["id"], "category": t["category"], "prompt_sha256": suite.digest(t["prompt"]),
                             "initial_files_sha256": suite.digest(json.dumps(t["files"], sort_keys=True)),
                             "tool_calls": 3, "tool_failures": 0, "error": None, "submitted": True, "passed": passed,
                             "elapsed_seconds": 1 if mode == "T1" else 2, "usage": [{"completion_tokens": 12}]}
                        out.write(json.dumps(r)+"\n")
            target = d/"result.json"
            paired.report(d, [d], target)
            summary = json.loads(target.read_bytes())
            self.assertEqual(summary["modes"]["T3"]["paired_difference"], 1/20)
            self.assertEqual(summary["modes"]["T3"]["tokens_per_success"], 12)
            self.assertEqual(summary["matched_budget"]["T3"]["retries_used"], 1)
            self.assertEqual(summary["matched_budget"]["T3"]["tool_calls_per_successful_solution"], 63/19)
            (d/"T2.agentic.manifest.json").write_text(json.dumps(dict(manifest, mode="T2", kv="q8", adapter_revision="a", adapter_sha256="h")))
            with self.assertRaisesRegex(ValueError, "settings differ"):
                paired.report(d, [], d/"unexpected.json")


if __name__ == "__main__":
    unittest.main()
