"""Exercise an exclusively owned local server using the Anthropic Messages API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import psutil


def soak(args):
    base = f"http://127.0.0.1:{args.port}"
    process = psutil.Process(args.pid)

    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        return urlopen(Request(base + path, payload, {"Content-Type": "application/json"}), timeout=900)

    def read(path, body=None):
        with request(path, body) as response:
            return json.load(response)

    def erase_after_disconnect():
        start = time.monotonic()
        while True:
            try:
                result = read("/slots/0?action=erase", {})
                return result["n_erased"], time.monotonic() - start
            except HTTPError as error:
                with error:
                    if error.code != 400 or json.load(error)["error"]["message"] != "slot 0 is busy with a request":
                        raise
                if time.monotonic() - start >= 30:
                    raise TimeoutError("cancelled request still holds slot 0 after 30 seconds") from error
                time.sleep(0.25)

    stats = read("/api/stats")
    if stats["ctx"] != 131072 or stats["backend"] != "cuda" or stats["model"] != args.model:
        raise RuntimeError("launch the named dedicated CUDA server at context 131072")
    if not any(conn.status == psutil.CONN_LISTEN and conn.laddr.port == args.port
               for conn in process.net_connections(kind="inet")):
        raise RuntimeError("PID does not own the server port")

    def message(prompt, past=None):
        turns = list(past or [])
        turns.append({"role": "user", "content": prompt})
        return {"model": args.model, "messages": turns, "temperature": 0, "max_tokens": 128}

    filler = "The build log records a successful test. "
    probe = "Report the marker."
    def count(n):
        return read("/v1/messages/count_tokens", message(filler * n + probe))["input_tokens"]
    lo, hi = 0, 131072
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(mid) <= 130500:
            lo = mid
        else:
            hi = mid - 1
    prefix = filler * lo
    started = time.monotonic()
    sequence = 0
    failures = 0
    with args.log.open("x", encoding="utf-8", buffering=1) as log:
        def record(phase, **data):
            live = read("/api/stats")
            mem = psutil.virtual_memory()
            process_memory = process.memory_info()
            log.write(json.dumps(dict(phase=phase, elapsed=time.monotonic()-started, sequence=sequence,
                                      rss=process_memory.rss, private_bytes=getattr(process_memory, "private", None),
                                      system_used=mem.used, vram=live["vram"],
                                      experts=live["experts"], cached=live["cached_tokens"], **data)) + "\n")

        def check_overlapping_requests():
            markers = [f"CLIENT-A-{sequence:06d}", f"CLIENT-B-{sequence:06d}"]
            ready = Barrier(2)
            def send_prompt(i):
                ready.wait(timeout=10)
                reply = read("/v1/messages", message("Reply with this marker only: " + markers[i]))
                text = "".join(b["text"] for b in reply["content"] if b["type"] == "text")
                return {"expected_marker": markers[i], "recalled": markers[i] in text,
                        "foreign_marker": markers[1-i] in text}
            with ThreadPoolExecutor(max_workers=2) as clients:
                results = list(clients.map(send_prompt, range(2)))
            record("concurrent_clients", results=results)
            return sum(not r["recalled"] or r["foreign_marker"] for r in results)

        failures += check_overlapping_requests()
        while (sequence < args.cycles if args.cycles is not None else time.monotonic() - started < args.seconds):
            marker = f"LOG-{sequence:06d}"
            question = f"Build session {sequence}. " + prefix + f"The marker is {marker}. Return exactly that marker."
            first = message(question)
            first["tools"] = [{"name": "record_marker", "description": "Record a build marker",
                              "input_schema": {"type":"object","properties":{"marker":{"type":"string"}},
                                               "required":["marker"]}}]
            n = read("/v1/messages/count_tokens", first)["input_tokens"]
            if not 130000 <= n <= 130944:
                raise RuntimeError(f"unexpected filled input size {n}")
            answer = read("/v1/messages", first)
            text = "".join(block["text"] for block in answer["content"] if block["type"] == "text")
            calls = [block for block in answer["content"] if block["type"] == "tool_use"]
            recalled = marker in text or any(block.get("name") == "record_marker"
                                           and block.get("input") == {"marker": marker} for block in calls)
            failures += int(not recalled)
            record("recall", tokens=n, passed=recalled, response=answer["content"],
                   cached_input_tokens=answer["usage"].get("cache_read_input_tokens"))
            history = first["messages"] + [{"role": "assistant", "content": answer["content"]}]
            continuation = [{"type": "tool_result", "tool_use_id": block["id"], "content": "Recorded."}
                            for block in calls]
            continuation.append({"type": "text", "text": "Call record_marker with that marker."})
            body = message(continuation, history)
            body["tools"] = first["tools"]
            cached_before = read("/api/stats")["cached_tokens"]
            result = read("/v1/messages", body)
            cache_hit = read("/api/stats")["cached_tokens"] > cached_before
            correct_tool = any(block.get("name") == "record_marker" and block.get("input") == {"marker": marker}
                               for block in result["content"] if block["type"] == "tool_use")
            failures += int(not cache_hit) + int(not correct_tool)
            record("tool", cache_hit=cache_hit, passed=correct_tool, response=result["content"],
                   cached_input_tokens=result["usage"].get("cache_read_input_tokens"),
                   stop_reason=result.get("stop_reason"), output_tokens=result["usage"]["output_tokens"])
            if calls:
                history = history + [{"role": "user", "content": continuation[:-1]},
                                     {"role": "assistant", "content": "Recorded."}]
            if sequence % 5 == 0:
                # In paired mode reserve the same generation budget across depths.
                # Natural assistant histories can fill the remaining context.
                review_history = (first["messages"] + [{"role": "assistant", "content": marker}]
                                  if args.cycles is not None else history)
                review = message("Write a numbered checklist of 40 distinct build validation steps. "
                                 "Explain each step in a complete sentence.", review_history)
                review.update(max_tokens=256, tools=first["tools"])
                review_input = read("/v1/messages/count_tokens", review)["input_tokens"]
                if review_input + review["max_tokens"] > stats["ctx"]:
                    raise RuntimeError("long-generation request exceeds the configured context")
                reply = read("/v1/messages", review)
                emitted = reply["usage"]["output_tokens"]
                failures += int(emitted < 128)
                record("long_generation", input_tokens=review_input, output_tokens=emitted,
                       stop_reason=reply.get("stop_reason"), passed=emitted >= 128)
            if args.cycles is not None:
                fixed_history = first["messages"] + [{"role": "assistant", "content": marker}]
                fixed = message("Call record_marker with that marker.", fixed_history)
                fixed["tools"] = first["tools"]
                fixed_input = read("/v1/messages/count_tokens", fixed)["input_tokens"]
                reply = read("/v1/messages", fixed)
                correct = any(block.get("name") == "record_marker" and block.get("input") == {"marker": marker}
                              for block in reply["content"] if block["type"] == "tool_use")
                failures += int(not correct)
                record("fixed_history_tool", input_tokens=fixed_input, passed=correct,
                       stop_reason=reply.get("stop_reason"), response=reply["content"])
            stream = message("Write a detailed review of the build history.", history)
            stream.update(stream=True, max_tokens=256)
            with request("/v1/messages", stream) as response:
                for line in response:
                    if b'"text_delta"' in line or b'"thinking_delta"' in line:
                        break
                else:
                    raise RuntimeError("stream ended before first generated delta")
            record("client_disconnected")
            erased, latency = erase_after_disconnect()
            record("reset", erased=erased, cleanup_seconds=latency)
            sequence += 1
        failures += check_overlapping_requests()
        record("finished", cycles=sequence, failed_checks=failures)
        if failures:
            raise RuntimeError(f"{failures} validation checks failed during the session")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--cycles", type=int, help="run an exact number of complete cycles for paired comparisons")
    stop.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args()
    if args.cycles is not None and args.cycles < 1:
        parser.error("cycle count must be positive")
    if args.seconds < 1:
        parser.error("duration must be positive")
    soak(args)
