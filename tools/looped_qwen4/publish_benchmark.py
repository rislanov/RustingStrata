"""Prepare a portable report from one completed baseline.ps1 run."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path


def report(directory):
    summaries = list(directory.glob("*-summary.json"))
    if len(summaries) != 1:
        raise ValueError("expected one benchmark summary in the run directory")
    path = summaries[0]
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if result["schema"] != "looped-qwen4.baseline.v1":
        raise ValueError("unexpected benchmark schema")
    for key in ("model_shards", "adapter_files"):
        result[key] = [{"name": Path(item["path"].replace("\\", "/")).name,
                        "sha256": item["sha256"].lower()} for item in result[key]]
    for row in result["rows"]:
        for metric in ("prefill_tok_s", "decode_tok_s"):
            values = row[metric]["values"]
            if len(values) != row["samples"] or statistics.median(values) != row[metric]["median"]:
                raise ValueError(f"inconsistent {metric} summary at {row['input_tokens']} tokens")
            row[metric]["sample_stdev"] = statistics.stdev(values)
    prefix = path.name.removesuffix("-summary.json")
    log = (directory / f"{prefix}.log").read_text(encoding="utf-8-sig")
    cache = re.findall(r"expert hit rate ([\d.]+)% \((\d+) misses\), cache swaps (\d+)", log)
    if len(cache) == 1:
        hit_rate, misses, swaps = cache[0]
        result["expert_cache_whole_run"] = {
            "hit_rate_pct": float(hit_rate), "misses": int(misses), "swaps": int(swaps)
        }
    traffic = re.findall(r"expert traffic: ([\d.]+) MB/token", log)
    if traffic:
        result["reported_expert_mb_per_token_range"] = [min(map(float, traffic)), max(map(float, traffic))]
    result["raw_sha256"] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (f"{prefix}-raw.json", f"{prefix}.log", path.name)
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = report(args.run)
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
