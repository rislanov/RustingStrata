import json
import unittest

from stream_bench import parse_stream


def data(event):
    return b"data: " + json.dumps(event).encode() + b"\n"


class StreamTests(unittest.TestCase):
    def test_provider_events_separate_prefill_and_visible_text(self):
        rows = [
            b": keepalive\n",
            data({"type": "message_start", "message": {"usage": {"input_tokens": 1024, "cache_read_input_tokens": 0}}}),
            data({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "plan"}}),
            data({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "def "}}),
            data({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "test"}}),
            data({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
            data({"type": "message_stop"}),
        ]
        result = parse_stream(rows, 10, iter([11, 11.1, 11.2, 11.3, 11.4, 11.5]).__next__)
        self.assertAlmostEqual(result["first_content_seconds"], 1.1)
        self.assertAlmostEqual(result["first_visible_seconds"], 1.2)
        self.assertEqual(result["decode_tokens_per_second"], 4)
        self.assertEqual(result["usage"]["output_tokens"], 2)
        self.assertEqual(result["text"], "def test")

    def test_tool_json_and_cache_accounting(self):
        rows = [
            data({"type": "message_start", "message": {"usage": {"input_tokens": 2, "cache_read_input_tokens": 1022}}}),
            data({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "name": "lookup"}}),
            data({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"id":1}'}}),
            data({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
            data({"type": "message_stop"}),
        ]
        result = parse_stream(rows, 0, iter(range(1, 6)).__next__)
        self.assertEqual(result["calls"], [{"name": "lookup", "json": '{"id":1}'}])
        self.assertEqual(result["usage"]["cache_read_input_tokens"], 1022)
        self.assertEqual(result["usage"]["input_tokens"], 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            parse_stream(rows[:-1], 0, iter(range(1, 6)).__next__)


if __name__ == "__main__":
    unittest.main()
