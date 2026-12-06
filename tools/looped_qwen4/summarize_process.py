"""Summarize a finished Windows process-counter JSONL for one API server."""
import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path


COUNTERS = (
    "rss_bytes", "lifetime_peak_rss_bytes", "private_bytes",
    "wddm_dedicated_bytes", "wddm_shared_bytes", "system_committed_bytes",
    "system_pages_in_per_second", "system_pages_out_per_second", "cpu_core_equivalents",
)


def summarize(raw, config, scope):
    rows = [json.loads(line) for line in raw.splitlines()]
    if not rows or len({(r["pid"], r["process_start_utc"]) for r in rows}) != 1:
        raise ValueError("expected samples from exactly one server process")
    summary = dict(config=config, scope=scope, raw_sha256=hashlib.sha256(raw).hexdigest(),
                   samples=len(rows), first_utc=rows[0]["timestamp_utc"],
                   last_utc=rows[-1]["timestamp_utc"],
                   samples_with_counter_errors=sum(bool(r["counter_errors"]) for r in rows))
    for key in COUNTERS:
        values = [r[key] for r in rows if r.get(key) is not None]
        summary[key] = dict(samples=len(values), peak=max(values, default=None),
                            last=values[-1] if values else None)
    cpu = [r["cpu_core_equivalents"] for r in rows if r.get("cpu_core_equivalents") is not None]
    summary["cpu_core_equivalents"]["median"] = statistics.median(cpu) if cpu else None
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "config", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--window", nargs=2, metavar=("START", "END"), type=datetime.fromisoformat,
                        help="Include samples within these two ISO timestamps (both require a UTC offset)")
    args = parser.parse_args()
    raw = args.samples.read_bytes()
    if args.window:
        start, end = args.window
        if start.tzinfo is None or end.tzinfo is None or start > end:
            parser.error("--window requires ordered timestamps with UTC offsets")
        raw = b"".join(line for line in raw.splitlines(keepends=True)
                       if start <= datetime.fromisoformat(json.loads(line)["timestamp_utc"]) <= end)
    result = summarize(raw, json.loads(args.config.read_bytes()), args.scope)
    if args.window:
        result.update(window_start_utc=start.astimezone(timezone.utc).isoformat(),
                      window_end_utc=end.astimezone(timezone.utc).isoformat())
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
