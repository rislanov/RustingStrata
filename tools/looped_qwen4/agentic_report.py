"""Pair the 20 repository tasks across depths and time-bounded T1 retries."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics

import agentic_eval
import paired_eval


def load(directory, mode, tasks):
    manifest = json.loads((directory / f"{mode}.agentic.manifest.json").read_bytes())
    for k in ("engine_revision", "engine_sha256", "model_revision", "model_sha256", "chat_template_sha256",
              "adapter_revision", "adapter_sha256", "model_name", "max_tokens", "max_tool_turns", "temperature", "top_p"):
        if k not in manifest:
            raise ValueError(f"missing model provenance or setting {k}")
    if any(bool(manifest[k]) != (mode != "T1") for k in ("adapter_revision", "adapter_sha256")):
        raise ValueError("inconsistent adapter provenance")
    if (manifest["mode"] != mode or manifest["suite_sha256"] != agentic_eval.digest(json.dumps(tasks, sort_keys=True))
            or manifest["tools_sha256"] != agentic_eval.digest(json.dumps(agentic_eval.TOOLS, sort_keys=True))
            or manifest["system_sha256"] != agentic_eval.digest(agentic_eval.SYSTEM)):
        raise ValueError("unexpected mode, task suite, system instruction or tools")
    rows = paired_eval.read_lines(directory / f"{mode}.agentic.jsonl")
    records = {r["task_id"]: r for r in rows}
    if len(rows) != len(tasks) or set(records) != {task["id"] for task in tasks}:
        raise ValueError("missing or duplicate agentic tasks")
    for task in tasks:
        r = records[task["id"]]
        if (r["prompt_sha256"] != agentic_eval.digest(task["prompt"]) or r["category"] != task["category"]
                or r["initial_files_sha256"] != agentic_eval.digest(json.dumps(task["files"], sort_keys=True))):
            raise ValueError(f"task provenance mismatch for {task['id']}")
        if not math.isfinite(r["elapsed_seconds"]) or r["elapsed_seconds"] <= 0:
            raise ValueError("expected a positive finite task duration")
        if type(r["passed"]) is not bool or (r["passed"] and (r["error"] or not r["submitted"])):
            raise ValueError("inconsistent task outcome")
        usage = r["usage"]
        r["output_tokens"] = None
        if usage and not r["error"] and all(isinstance(u, dict) and type(u.get("completion_tokens")) is int
                                            and u["completion_tokens"] >= 0 for u in usage):
            r["output_tokens"] = sum(u["completion_tokens"] for u in usage)
    return manifest, records


def attempt(records):
    timing = {k: {"elapsed_seconds": r["elapsed_seconds"], "error": r["error"], "tool_calls": r["tool_calls"],
                  "response": {"usage": {"completion_tokens": r["output_tokens"]}}} for k, r in records.items()}
    return None, timing, {k: r["passed"] for k, r in records.items()}


def report(directory, retries, output):
    tasks = agentic_eval.tasks()
    runs = {mode: load(directory, mode, tasks) for mode in ("T1", "T2", "T3")}
    reference, control = runs["T1"]
    varying = {"mode", "adapter_sha256", "adapter_revision"}
    settings = {k: v for k, v in reference.items() if k not in varying}
    attempts = [attempt(control)]
    for retry in retries:
        config, rows = load(retry, "T1", tasks)
        if config != reference:
            raise ValueError("T1 retry settings differ")
        attempts.append(attempt(rows))
    out = {"provenance": {}, "modes": {}, "matched_budget": {}, "t1_retry_rounds": len(retries)}
    for mode, (config, rows) in runs.items():
        if settings != {k: v for k, v in config.items() if k not in varying}:
            raise ValueError("agentic run settings differ")
        out["provenance"][mode] = config
        wins = sum(r["passed"] for r in rows.values())
        duration = sum(r["elapsed_seconds"] for r in rows.values())
        calls = sum(r["tool_calls"] for r in rows.values())
        tokens = [r["output_tokens"] for r in rows.values()]
        changes = [int(rows[k]["passed"]) - int(control[k]["passed"]) for k in control]
        rng = random.Random(20261205)
        boot = sorted(sum(rng.choices(changes, k=len(rows))) / len(rows) for _ in range(5000))
        out["modes"][mode] = {"tasks": len(rows), "passed": wins, "failed_attempts": len(rows)-wins,
                              "request_errors": sum(r["error"] is not None for r in rows.values()),
                              "success_fraction": wins/len(rows), "paired_difference": statistics.mean(changes),
                              "paired_bootstrap_95": [boot[125], boot[4874]], "seconds": duration,
                              "successful_tasks_per_hour": wins*3600/duration,
                              "median_success_seconds": statistics.median(r["elapsed_seconds"] for r in rows.values()
                                                                          if r["passed"]) if wins else None,
                              "tokens_per_success": sum(tokens)/wins if wins and None not in tokens else None,
                              "tool_calls": calls, "tool_calls_per_success": calls/wins if wins else None,
                              "tool_failures": sum(r["tool_failures"] for r in rows.values()),
                              "per_task": {k: {field: r[field] for field in ("category", "passed", "submitted", "elapsed_seconds",
                                                                            "output_tokens", "tool_calls", "tool_failures")} for k, r in rows.items()}}
        if mode != "T1" and retries:
            budgets = {k: r["elapsed_seconds"] for k, r in rows.items()}
            out["matched_budget"][mode] = paired_eval.budget_metrics(control.keys(), attempts, budgets, bool)
    with output.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--retry-directory", type=Path, action="append", default=[])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report(args.directory, args.retry_directory, args.output)
