"""Run a pinned EvalPlus Docker image against one immutable HumanEval+ sample file."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import paired_eval


def score(image, dataset, samples):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("supply the exact locally built image ID from docker image inspect")
    samples = samples.resolve(strict=True)
    output = samples.with_suffix(".eval_results.json")
    provenance = samples.with_suffix(".scoring.json")
    if output.exists() or provenance.exists():
        raise FileExistsError("this submission already has scoring artifacts")
    tasks = paired_eval.load_tasks(dataset)
    originals = samples.read_bytes()
    rows = [json.loads(line) for line in originals.splitlines()]
    by_id = {r["task_id"]: r["solution"] for r in rows}
    if len(rows) != len(tasks) or set(by_id) != {t["task_id"] for t in tasks}:
        raise ValueError("expected one submission per HumanEval+ task")
    with tempfile.TemporaryDirectory(prefix="qwen4-evalplus-") as scratch:
        work = Path(scratch).resolve()
        data = work / "dataset.jsonl"
        with gzip.open(dataset, "rb") as compressed:
            data.write_bytes(compressed.read())
        results = work / "output"
        results.mkdir(mode=0o777)
        results.chmod(0o777)
        command = ["docker", "run", "--rm", "--pull=never", "--network", "none", "--read-only",
                   "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                   "--memory", "4g", "--cpus", "4", "--pids-limit", "256", "--tmpfs", "/tmp:rw,size=2g",
                   "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/cache", "--env", "OPENBLAS_NUM_THREADS=1",
                   "--env", "HUMANEVAL_OVERRIDE_PATH=/dataset.jsonl", "--mount",
                   f"type=bind,source={data},target=/dataset.jsonl,readonly", "--mount",
                   f"type=bind,source={samples},target=/submissions.jsonl,readonly", "--mount",
                   f"type=bind,source={results},target=/results", image, "evalplus.evaluate", "--dataset", "humaneval",
                   "--samples", "/submissions.jsonl", "--parallel", "2", "--output_file", "/results/scored.json"]
        subprocess.run(command, check=True)
        result_file = results / "scored.json"
        if result_file.is_symlink() or not result_file.is_file() or result_file.stat().st_size > 64 * 1024**2:
            raise ValueError("missing or oversized scorer output")
        raw = result_file.read_bytes()
        report = json.loads(raw)
        if report.get("hash") != "fe585eb4df8c88d844eeb463ea4d0302" or set(report["eval"]) != set(by_id):
            raise ValueError("official results do not match the pinned dataset")
        for task, matches in report["eval"].items():
            if len(matches) != 1 or matches[0]["solution"] != by_id[task]:
                raise ValueError(f"official result does not match the original submission for {task}")
            if any(matches[0][key] not in ("pass", "fail", "timeout") for key in ("base_status", "plus_status")):
                raise ValueError(f"missing official base or plus status for {task}")
        if samples.read_bytes() != originals:
            raise ValueError("submission file changed during scoring")
        metadata = {"image": image, "evalplus_revision": paired_eval.EVALPLUS_REVISION,
                    "dataset_sha256": paired_eval.DATA_SHA256, "samples_sha256": hashlib.sha256(originals).hexdigest(),
                    "result_sha256": hashlib.sha256(raw).hexdigest(), "official_parallel": 2,
                    "docker_cpus": 4, "docker_memory": "4g", "docker_network": "none"}
        with output.open("xb") as f:
            f.write(raw)
        with provenance.open("x", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--image", required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--samples", type=Path, required=True)
    args = cli.parse_args()
    score(args.image, args.dataset, args.samples)
