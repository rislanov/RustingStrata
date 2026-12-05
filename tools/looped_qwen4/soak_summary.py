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
        cycles.append(dict(sequence=sequence, input_tokens=phases["recall"]["tokens"],
                           recall=phases["recall"]["passed"], tool=phases["tool"]["passed"],
                           prefix_hit=phases["tool"]["cache_hit"], erased=reset["erased"],
                           cleanup_seconds=reset["cleanup_seconds"], rss_after_reset_bytes=reset["rss"]))
    last = rows[-1]
    finished = last["phase"] == "finished"
    if finished and last["cycles"] != len(cycles):
        raise ValueError("cycle count differs from terminal record")
    return dict(finished=finished, observed_seconds=last["elapsed"], completed_cycles=cycles,
                terminal_failed_checks=last["failed_checks"] if finished else None,
                median_cleanup_seconds=median(r["cleanup_seconds"] for r in cycles) if cycles else None,
                sustained_generations=[dict(sequence=r["sequence"], emitted=r["output_tokens"],
                                            passed=r["passed"]) for r in rows if r["phase"] == "long_generation"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    print(json.dumps(summarize(cli.parse_args().log), indent=2, allow_nan=False))
