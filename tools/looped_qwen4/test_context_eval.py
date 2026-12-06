"""Offline calibration, pairing and grading checks; no model or network required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import context_eval as ev


def fake_count(body):
    return len(body["messages"][0]["content"]) // 4 + 120


class ContextTests(unittest.TestCase):
    def test_calibration_at_all_lengths(self):
        for length in ev.CONTEXTS:
            for kind in ev.KINDS:
                c = ev.plan_case("fixture", kind, 0, length, fake_count)
                rows = ev.noise_rows(kind, 0, c["noise"])
                body, _ = ev.payload("fixture", kind, 0, rows, len(rows), c["pad"])
                self.assertEqual(ev.digest(body), c["payload_sha256"])
                self.assertLessEqual(c["input_tokens"] + ev.BUDGET, length)
                self.assertGreaterEqual(c["input_tokens"] + ev.BUDGET, length - 3)

    def test_grading(self):
        for k in ev.KINDS:
            _, _, truth = ev.response_case(k, 2)
            block = {"type": "tool_use", "name": "schedule_rollout", "input": truth} if k == "tool" else {
                "type": "text", "text": json.dumps(truth)}
            self.assertTrue(ev.scored({"content": [block]}, k, truth)[0])
            self.assertFalse(ev.scored({"content": []}, k, truth)[0])
        _, _, truth = ev.response_case("tool", 3)
        self.assertFalse(ev.scored({"content": [{"type": "tool_use", "name": "other", "input": truth}]}, "tool", truth)[0])
        self.assertFalse(ev.scored({"content": [{"type": "text", "text": '{"limit":true}'}]}, "lookup", {"limit": 1})[0])

    def test_first_object_diagnostic(self):
        case = {"kind": "trace", "seed": 0}
        truth = json.dumps(ev.response_case("trace", 0)[2])
        for text, expected in (
            ("Result: " + truth + " (computed)", True),
            ('{"admitted":77} corrected to ' + truth, False),
            ('{unfinished followed by ' + truth, False),
            ("", False),
        ):
            with self.subTest(text=text):
                row = {"case": case, "error": None,
                       "response": {"content": [{"type": "text", "text": text}]}}
                self.assertEqual(ev.correct_first_object(row), expected)
        self.assertFalse(ev.correct_first_object({"case": case, "error": "timeout", "response": None}))

    def test_records_pairing_and_incomplete_run(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            cases = []
            answers = {}
            for context in ev.CONTEXTS:
                for k in ev.KINDS:
                    for s in ev.SEEDS:
                        body, truth = ev.payload("fixture", k, s, [], 0, 0)
                        cases.append({"id": f"{context}/{k}/{s}", "context": context, "kind": k, "seed": s,
                                      "noise": 0, "pad": 0, "input_tokens": 12, "payload_sha256": ev.digest(body)})
                        answers[ev.digest(body)] = (k, truth)
            ev.emit(d/"cases", {"schema": ev.SCHEMA, "model": "fixture", "budget": ev.BUDGET, "cases": cases})
            def reply(url, path, body):
                k, truth = answers[ev.digest(body)]
                block = {"type": "tool_use", "name": "schedule_rollout", "input": truth} if k == "tool" else {
                    "type": "text", "text": json.dumps(truth)}
                return {"content": [block], "stop_reason": "max_tokens" if k == "trace" else "end_turn",
                        "usage": {"input_tokens": 5, "cache_read_input_tokens": 7, "output_tokens": 3}}
            base = dict(engine_revision="e", engine_sha256="h", model_revision="r", model_sha256="g", model_name="fixture",
                        chat_template_sha256="tpl", kv="f16", adapter_revision=None, adapter_sha256=None)
            for mode in ["T1", "T2", "T3"]:
                cfg = dict(base, mode=mode)
                if mode != "T1":
                    cfg.update(adapter_revision="a", adapter_sha256=mode)
                ev.emit(d/mode, cfg)
                with patch.object(ev, "post", reply), patch("builtins.print"):
                    ev.run(SimpleNamespace(cases=d/"cases", config=d/mode, output=d, url="mock"))
            paths = [d/f"{m}.jsonl" for m in ("T1", "T2", "T3")]
            args = SimpleNamespace(results=paths, output=d/"report")
            ev.report(args)
            self.assertTrue(all(r["accuracy"] == 1 and r["paired_delta"] == 0 for r in ev.read(args.output)))
            summaries = [r for r in ev.read(args.output) if r["context"] == ev.CONTEXTS[0] and r["workload"] == "all"]
            self.assertEqual(len({r["cases_sha256"] for r in summaries}), 1)
            self.assertTrue(all(r["stopped_at_token_limit"] == len(ev.SEEDS) for r in summaries))
            self.assertEqual([r["config"]["adapter_sha256"] for r in summaries], [None, "T2", "T3"])
            q8rows = [json.loads(line) for line in paths[2].read_text().splitlines()]
            for r in q8rows:
                r["config"]["kv"] = "q8"
                r["correct"] = False
            q8 = d/"q8.jsonl"
            q8.write_text("\n".join(map(json.dumps, q8rows)))
            kvargs = SimpleNamespace(results=[q8, paths[2]], output=d/"paired-kv", precision=True)
            ev.report(kvargs)
            comparisons = [r for r in ev.read(kvargs.output) if r["kv"] == "q8"]
            self.assertTrue(comparisons and all(r["paired_delta"] == -1 and r["control"] == "f16" for r in comparisons))
            self.assertTrue(all(r["paired_gains"] == 0 and r["paired_losses"] == r["cases"] for r in comparisons))
            for r in q8rows:
                r["config"]["adapter_sha256"] = "another-adapter"
            q8.write_text("\n".join(map(json.dumps, q8rows)))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                ev.report(kvargs)
            lines = paths[1].read_text().splitlines()
            paths[1].write_text("\n".join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                ev.report(args)


if __name__ == "__main__":
    unittest.main()
