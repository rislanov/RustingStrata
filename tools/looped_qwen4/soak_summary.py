"""Summarize completed soak cycles without copying generated answers."""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("empty soak log")
    resets = [row for row in rows if row["phase"] == "reset"]
    cycles = []
    for sequence, reset in enumerate(resets):
        if reset["sequence"] != sequence:
            raise ValueError("missing or duplicate reset sequence")
        phases = {}
        for row in rows:
            if row["sequence"] == sequence and row["phase"] in ("recall", "tool", "client_disconnected"):
                if row["phase"] in phases:
                    raise ValueError("duplicate phase in a completed cycle")
                phases[row["phase"]] = row
        if set(phases) != {"recall", "tool", "client_disconnected"}:
            raise ValueError("missing phase in a completed cycle")
        tool = phases["tool"]
        calls = sum(block["type"] == "tool_use" for block in tool["response"])
        text_blocks = [block["text"] for block in tool["response"] if block["type"] == "text"]
        marker = f"LOG-{sequence:06d}"
        cycles.append(dict(tool_call_count=calls, tool_stop_reason=tool.get("stop_reason"),
                           followup_text_contains_marker=any(marker in text for text in text_blocks),
                           followup_text_names_tool=any("record_marker" in text for text in text_blocks),
                           tool_output_tokens=tool.get("output_tokens"), sequence=sequence, input_tokens=phases["recall"]["tokens"],
                           recall=phases["recall"]["passed"], tool=phases["tool"]["passed"],
                           prefix_hit=tool["cache_hit"], erased=reset["erased"],
                           recall_cached_tokens=phases["recall"].get("cached_input_tokens"),
                           tool_cached_tokens=tool.get("cached_input_tokens"),
                           cleanup_seconds=reset["cleanup_seconds"], rss_after_reset_bytes=reset["rss"],
                           private_after_reset_bytes=reset.get("private_bytes")))
    last = rows[-1]
    finished = last["phase"] == "finished"
    if finished and last["cycles"] != len(cycles):
        raise ValueError("cycle count differs from terminal record")
    return dict(finished=finished, observed_seconds=last["elapsed"], completed_cycles=cycles,
                concurrent_clients=[dict(sequence=r["sequence"], clients=len(r["results"]),
                                         recalled=sum(c["recalled"] for c in r["results"]),
                                         foreign_markers=sum(c["foreign_marker"] for c in r["results"]))
                                    for r in rows if r["phase"] == "concurrent_clients"],
                fixed_history_tools=[dict(sequence=r["sequence"], input_tokens=r["input_tokens"],
                                          passed=r["passed"], stop_reason=r["stop_reason"])
                                     for r in rows if r["phase"] == "fixed_history_tool"],
                terminal_failed_checks=last["failed_checks"] if finished else None,
                median_cleanup_seconds=median(r["cleanup_seconds"] for r in cycles) if cycles else None,
                sustained_generations=[dict(sequence=r["sequence"], input_tokens=r["input_tokens"],
                                            emitted=r["output_tokens"], stop_reason=r["stop_reason"],
                                            passed=r["passed"]) for r in rows if r["phase"] == "long_generation"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    print(json.dumps(summarize(cli.parse_args().log), indent=2, allow_nan=False))
