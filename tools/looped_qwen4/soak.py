"""Exercise an exclusively owned local server using the Anthropic Messages API."""
import argparse
import json
from pathlib import Path
import time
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
    with args.log.open("x", encoding="utf-8", buffering=1) as log:
        def record(phase, **data):
            live = read("/api/stats")
            mem = psutil.virtual_memory()
            log.write(json.dumps(dict(phase=phase, elapsed=time.monotonic()-started, sequence=sequence,
                                      rss=process.memory_info().rss, system_used=mem.used, vram=live["vram"],
                                      experts=live["experts"], cached=live["cached_tokens"], **data)) + "\n")

        while time.monotonic() - started < args.seconds:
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
            if marker not in text:
                raise RuntimeError(f"lost marker in conversation {sequence}")
            record("recall", tokens=n)
            history = first["messages"] + [{"role": "assistant", "content": text}]
            body = message("Call record_marker with that marker.", history)
            body["tools"] = first["tools"]
            cached_before = read("/api/stats")["cached_tokens"]
            result = read("/v1/messages", body)
            if read("/api/stats")["cached_tokens"] <= cached_before:
                raise RuntimeError("multi-turn continuation did not reuse a prefix")
            if not any(block.get("name") == "record_marker" and block.get("input") == {"marker": marker}
                       for block in result["content"] if block["type"] == "tool_use"):
                raise RuntimeError(f"incorrect tool arguments in conversation {sequence}")
            record("tool")
            stream = message("Write a detailed review of the build history.", history)
            stream.update(stream=True, max_tokens=256)
            with request("/v1/messages", stream) as response:
                for line in response:
                    if b'"text_delta"' in line or b'"thinking_delta"' in line:
                        break
                else:
                    raise RuntimeError("stream ended before first generated delta")
            record("client_disconnected")
            erased = read("/slots/0?action=erase", {})
            record("reset", erased=erased["n_erased"])
            sequence += 1
        record("finished", cycles=sequence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=7200)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("duration must be positive")
    soak(args)
