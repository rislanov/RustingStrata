"""Measure streamed code, review and tool workloads on an isolated local RustingStrata server."""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import context_eval as context


def request_body(model, kind, length, repetition, rows, n, pad):
    prefix = f"Build record {kind}-{length}-{repetition}. Read the repository.\n"
    service = "alloc_v3"
    code = """# lib/stock.py
def take_stock(stock, requested):
    if requested < 0:
        return stock
    return stock - min(stock, requested)
"""
    suffix = {
        "coding": """Write a complete Python unittest suite for take_stock. Include at least twelve named tests for distinct boundaries and explain each invariant in its docstring. Respond with Python source.""",
        "review": """Review take_stock before it handles untrusted order quantities. Evaluate the integer-only contract, negative inventory, input validation and conservation invariant. Give precise examples and proposed tests for each finding.""",
        "tool": """Use inspect_service exactly once with the service from deploy.py, the line count in queue.py and the release branch from branches.py.""",
    }[kind]
    splits = [n // 4, n // 2, 3 * n // 4]
    pieces = [prefix, code, *rows[:splits[0]], f'# deploy.py\nSERVICE = "{service}"\n',
              *rows[splits[0]:splits[1]], '# queue.py\nPENDING = 17\n',
              *rows[splits[1]:splits[2]], '# branches.py\nACTIVE = "stable"\n',
              *rows[splits[2]:n], "# pad:" + " x" * pad, "\n" + suffix]
    body = {"model": model, "messages": [{"role": "user", "content": "".join(pieces)}],
            "temperature": 0, "max_tokens": 128, "thinking": {"type": "disabled"}, "stream": True}
    if kind == "tool":
        body["tools"] = [{"name": "inspect_service", "description": "Inspect the specified deployment queue.",
                          "input_schema": {"type": "object", "properties": {
                              "service": {"type": "string"}, "pending": {"type": "integer"}, "branch": {"type": "string"}},
                              "required": ["service", "pending", "branch"]}}]
    return body


def correct_tool_call(calls):
    if len(calls) != 1 or calls[0]["name"] != "inspect_service":
        return False
    try:
        arguments = json.loads(calls[0]["json"])
    except json.JSONDecodeError:
        return False
    return arguments == {"service": "alloc_v3", "pending": 17, "branch": "stable"}


def prepare(args):
    cases = []
    for length in args.lengths:
        if not 1024 <= length <= 130944:
            raise ValueError("length must be between 1024 and 130944")
        for k in ("coding", "review", "tool"):
            for rep in range(1 + (5 if length <= 4096 else 3)):
                rows = context.noise_rows(k, rep, length // 12)
                make = lambda n, pad=0: request_body(args.model, k, length, rep, rows, n, pad)
                count = lambda body: context.post(args.url, "/v1/messages/count_tokens", body)["input_tokens"]
                if count(make(len(rows))) <= length or count(make(0)) > length:
                    raise ValueError("unable to bracket prompt size")
                n = context.last_fit(lambda m: count(make(m)), len(rows), length)
                pad = context.last_fit(lambda m: count(make(n, m)), 128, length)
                body = make(n, pad)
                measured = count(body)
                if not length - 3 <= measured <= length:
                    raise ValueError("prompt size outside tolerance")
                cases.append({"kind": k, "length": length, "rep": rep, "n": n, "pad": pad,
                              "input_tokens": measured, "sha256": context.digest(body)})
    context.emit(args.cases, {"model": args.model, "schema": "looped-qwen4.stream.v1", "cases": cases})


def parse_stream(lines, start, clock):
    stats, content, calls = {}, [], {}
    first = first_thinking = prefilled = finished = stop = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        when = clock() - start
        kind = event["type"]
        if kind == "message_start":
            prefilled = when
            stats.update(event["message"]["usage"])
        elif kind == "content_block_start" and event["content_block"]["type"] == "tool_use":
            calls[event["index"]] = {"name": event["content_block"]["name"], "json": ""}
            if first is None:
                first = when
        elif kind == "content_block_delta":
            delta = event["delta"]
            if delta["type"] == "text_delta" and delta.get("text"):
                content.append(delta["text"])
                if first is None:
                    first = when
            elif delta["type"] == "thinking_delta" and delta.get("thinking") and first_thinking is None:
                first_thinking = when
            elif delta["type"] == "input_json_delta":
                calls[event["index"]]["json"] += delta["partial_json"]
        elif kind == "message_delta":
            stop = event["delta"].get("stop_reason")
            stats.update(event.get("usage", {}))
        elif kind == "message_stop":
            finished = when
        elif kind == "error":
            raise ValueError(str(event))
    if stop is None or prefilled is None or finished is None or finished <= prefilled or "output_tokens" not in stats:
        raise ValueError("incomplete streamed response or missing token usage")
    first_content = min((t for t in (first, first_thinking) if t is not None), default=None)
    return {"usage": stats, "first_content_seconds": first_content, "first_visible_seconds": first, "message_start_seconds": prefilled,
            "elapsed_seconds": finished, "stop_reason": stop, "text": "".join(content), "calls": list(calls.values()),
            "decode_tokens_per_second": stats["output_tokens"] / (finished - prefilled)}


def run(args):
    if urlsplit(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("supply an isolated local engine")
    manifest, config = context.read(args.cases), context.read(args.config)
    if config["mode"] not in ("T1", "T2", "T3") or config["model_name"] != manifest["model"]:
        raise ValueError("unexpected mode or alias")
    for field in ("engine_revision", "engine_sha256", "model_revision", "model_sha256",
                  "chat_template_sha256", "adapter_revision", "adapter_sha256", "kv", "threads", "mtp", "ctx"):
        if field not in config:
            raise ValueError("missing provenance field " + field)
    with Path(args.output).open("x", encoding="utf-8") as out:
        for case in manifest["cases"]:
            k, n, rep = case["kind"], case["n"], case["rep"]
            rows = context.noise_rows(k, rep, n)
            body = request_body(manifest["model"], k, case["length"], rep, rows, n, case["pad"])
            if context.digest(body) != case["sha256"]:
                raise ValueError("prompt identity mismatch")
            for phase in ("new", "repeat"):
                row = {"case": case, "phase": phase, "config": config}
                try:
                    req = urllib.request.Request(args.url.rstrip("/") + "/v1/messages", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                    started = time.monotonic()
                    with urllib.request.urlopen(req, timeout=3600) as response:
                        result = parse_stream(response, started, time.monotonic)
                    row.update(result)
                    usage = result["usage"]
                    if usage["input_tokens"] + usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0) != case["input_tokens"]:
                        raise ValueError("unexpected runtime prompt usage")
                    if k == "tool":
                        row["tool_correct"] = correct_tool_call(result["calls"])
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    row["error"] = str(exc)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()


def summary(args):
    rows = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines()]
    manifest = context.read(args.cases)
    cases = {case["sha256"]: case for case in manifest["cases"]}
    if len(cases) != len(manifest["cases"]):
        raise ValueError("duplicated request in case manifest")
    expected = {(digest, phase) for digest in cases for phase in ("new", "repeat")}
    observed = {(r["case"]["sha256"], r["phase"]) for r in rows}
    if not rows or observed != expected or len(observed) != len(rows):
        raise ValueError("missing or duplicated request pair")
    if any(r["case"] != cases[r["case"]["sha256"]] for r in rows):
        raise ValueError("streamed case metadata differs from manifest")
    if any(r["config"] != rows[0]["config"] for r in rows):
        raise ValueError("mixed configuration in streamed measurements")
    cold = {r["case"]["sha256"]: r for r in rows if r["phase"] == "new"}
    groups = {}
    for r in rows:
        case = r["case"]
        if case["rep"] == 0:
            continue
        groups.setdefault((case["kind"], case["length"], r["phase"]), []).append(r)
    stats = []
    for (kind, length, phase), group in groups.items():
        good = [r for r in group if "error" not in r]
        expected = 5 if length <= 4096 else 3
        if sorted(r["case"]["rep"] for r in group) != list(range(1, expected + 1)):
            raise ValueError("missing or duplicated repetitions")
        rec = {"kind": kind, "requested_input": length, "phase": phase, "samples": len(group),
               "errors": len(group) - len(good), "decoded_128_samples": sum(r["usage"]["output_tokens"] == 128 for r in good)}
        if phase == "repeat" and kind in ("coding", "review"):
            pairs = [(cold[r["case"]["sha256"]], r) for r in good]
            pairs = [(first, repeat) for first, repeat in pairs if "error" not in first]
            rec["successful_request_pairs"] = len(pairs)
            rec["identical_visible_text_pairs"] = sum(first["text"] == repeat["text"] for first, repeat in pairs)
        metrics = {k: [r[k] for r in good if r.get(k) is not None] for k in
                   ("first_content_seconds", "first_visible_seconds", "elapsed_seconds", "message_start_seconds", "decode_tokens_per_second")}
        for k in ("output_tokens", "input_tokens", "cache_read_input_tokens"):
            metrics[k] = [r["usage"].get(k, 0) for r in good]
        for k, values in metrics.items():
            rec[k] = ({"min": min(values), "median": statistics.median(values), "max": max(values),
                       "n": len(values), "stdev": statistics.stdev(values) if len(values) > 1 else None}
                      if values else None)
        if kind == "tool":
            rec["correct_tool_calls"] = sum(bool(r.get("tool_correct")) for r in good)
        stats.append(rec)
    context.emit(args.output, {"config": rows[0]["config"], "case_manifest_sha256": context.digest(manifest), "rows": stats})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--lengths", nargs="+", type=int, default=[1024, 130944])
    p.set_defaults(fn=prepare)
    p = sub.add_parser("run")
    for name in ("url", "config", "cases", "output"):
        p.add_argument("--" + name, required=True)
    p.set_defaults(fn=run)
    p = sub.add_parser("summary")
    p.add_argument("--records", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(fn=summary)
    opts = cli.parse_args()
    opts.fn(opts)
