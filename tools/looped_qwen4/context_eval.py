"""Calibrate and score deterministic long-context code and tool-use cases."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
import time
import urllib.request
from urllib.parse import urlsplit

KINDS = ("lookup", "dependency", "trace", "instruction", "tool")
CONTEXTS = (32768, 65536, 131072)
BUDGET = 128
SEEDS = range(4)
SCHEMA = "qwen4-context-eval-v1"


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def emit(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def post(url, path, payload):
    if urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("supply an isolated local engine")
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as response:
        return json.load(response)


def response_case(kind, seed):
    # The target has a fresh identity in every trial. Active and retired releases
    # coexist so the instruction-following case must choose the right revision.
    rng = random.Random(int(digest([kind, seed])[:16], 16))
    word = lambda: f"{rng.getrandbits(32):08x}"
    alias, service, team, region, release, retired = [word() for _ in range(6)]
    limit, deduction = rng.randint(20, 80), rng.randint(2, 14)
    fragments = [
        f'# gateway/aliases.py\nROUTES["{alias}"] = "{service}"',
        f'# services/{service}/owner.py\nTEAM = "{team}"\nLIMIT = {limit}',
        f'# regions/by_team.py\nZONE["{team}"] = "{region}"\nRESERVE["{region}"] = {deduction}',
        f'# releases/{service}.py\nACTIVE = "{release}"\nRETIRED = "{retired}"',
    ]
    rng.shuffle(fragments)
    if kind == "lookup":
        question = f"What is LIMIT in services/{service}/owner.py?"
        answer = {"limit": limit}
    elif kind == "dependency":
        question = f"Resolve route {alias} through the owner registry and return the team's zone."
        answer = {"zone": region}
    elif kind == "trace":
        question = f"Route {alias} receives 100 units. Admission takes min(request, LIMIT) minus the zone's RESERVE. Return the admitted units."
        answer = {"admitted": limit - deduction}
    elif kind == "instruction":
        question = f"Return only the retired release for the service behind route {alias}. Exclude the active release."
        answer = {"retired": retired}
    else:
        question = f"For route {alias}, call schedule_rollout once. Use its active release, its owner's zone, and LIMIT minus the zone reserve."
        answer = {"service": service, "release": release, "zone": region, "capacity": limit - deduction}
    return fragments, question, answer


def noise_rows(kind, seed, count):
    # These records use the same language and fields as the relevant modules.
    rng = random.Random(int(digest(["distractors", kind, seed])[:16], 16))
    rows = []
    for _ in range(count):
        key, val = rng.getrandbits(48), rng.getrandbits(48)
        rows.append(f'# projects/{key:x}.py\nOWNER["{key:x}"] = "{val:x}"; LIMIT = {val % 96}; ACTIVE = "{key ^ val:x}"\n')
    return rows


def payload(model, kind, seed, rows, count, pad):
    fragments, question, answer = response_case(kind, seed)
    # Every case contains relevant records near the beginning, two intermediate
    # locations, and the end. Limit slices never concatenate all evidence at the tail.
    cuts = [count * fraction // 100 for fraction in (3, 31, 67, 95)]
    parts = []
    start = 0
    for end, fact in zip(cuts, fragments):
        parts.extend(rows[start:end])
        parts.append(fact + "\n")
        start = end
    parts.extend(rows[start:count])
    parts.append("# index padding:" + " x" * pad + "\n")
    prompt = "Repository snapshot\n" + "".join(parts) + "\nRequest\n" + question
    if kind != "tool":
        prompt += "\nReturn a JSON object with precisely these keys: " + ", ".join(answer)
    body = {"model": model, "max_tokens": BUDGET, "temperature": 0,
            "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": prompt}]}
    if kind == "tool":
        body["tools"] = [{"name": "schedule_rollout", "description": "Schedule the requested service release.",
                          "input_schema": {"type": "object", "properties": {
                              key: {"type": "integer" if isinstance(value, int) else "string"}
                              for key, value in answer.items()}, "required": list(answer)}}]
    return body, answer


def last_fit(count, hi, target):
    lo = 0
    while lo < hi:
        k = (lo + hi + 1) // 2
        if count(k) <= target:
            lo = k
        else:
            hi = k - 1
    return lo


def plan_case(model, kind, seed, context, counter):
    target = context - BUDGET
    # Measure the actual templated request, including the tool schema.
    rows = noise_rows(kind, seed, context // 12)
    def count(n, pad=0):
        return counter(payload(model, kind, seed, rows, n, pad)[0])
    if count(len(rows)) <= target or count(0) > target:
        raise ValueError("prompt-length calibration failed to bracket the target")
    n = last_fit(count, len(rows), target)
    pad = last_fit(lambda k: count(n, k), 128, target)
    body, _ = payload(model, kind, seed, rows, n, pad)
    actual = counter(body)
    if not target - 3 <= actual <= target:
        raise ValueError(f"token counts unsupported for this tokenizer: {actual} vs {target}")
    return {"id": f"{context}/{kind}/{seed}", "context": context, "kind": kind, "seed": seed,
            "noise": n, "pad": pad, "input_tokens": actual, "payload_sha256": digest(body)}


def prepare(args):
    cases = []
    for context, kind, seed in itertools.product(CONTEXTS, KINDS, SEEDS):
        counter = lambda body: post(args.url, "/v1/messages/count_tokens", body)["input_tokens"]
        cases.append(plan_case(args.model, kind, seed, context, counter))
        print(cases[-1]["id"], cases[-1]["input_tokens"], flush=True)
    emit(args.cases, {"schema": SCHEMA, "model": args.model, "budget": BUDGET, "cases": cases})


def scored(reply, kind, answer):
    blocks = reply["content"]
    calls = [b for b in blocks if b["type"] == "tool_use"]
    if kind == "tool":
        valid = len(calls) == 1 and calls[0]["name"] == "schedule_rollout" and digest(calls[0]["input"]) == digest(answer)
    else:
        content = "".join(b["text"] for b in blocks if b["type"] == "text")
        try:
            # No Markdown stripping, JSON repair, or second request.
            valid = not calls and digest(json.loads(content)) == digest(answer)
        except (ValueError, TypeError):
            valid = False
    return valid, len(calls)


def run(args):
    manifest, config = read(args.cases), read(args.config)
    required = ("mode", "engine_revision", "engine_sha256", "model_revision", "model_sha256",
                "adapter_revision", "adapter_sha256", "chat_template_sha256", "model_name")
    if any(k not in config for k in required) or config["mode"] not in ("T1", "T2", "T3"):
        raise ValueError("missing or invalid engine provenance")
    if config["mode"] == "T1" and (config["adapter_revision"] or config["adapter_sha256"]):
        raise ValueError("the T1 control must use stock weights")
    if config["mode"] != "T1" and not (config["adapter_revision"] and config["adapter_sha256"]):
        raise ValueError("a loop run requires its adapter revision and digest")
    if manifest["schema"] != SCHEMA or config["model_name"] != manifest["model"] or manifest["budget"] != BUDGET:
        raise ValueError("incompatible case manifest")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # A new run preserves any previous failure or partial record.
    with (out / f'{config["mode"]}.jsonl').open("x", encoding="utf-8") as f:
        for c in manifest["cases"]:
            rows = noise_rows(c["kind"], c["seed"], c["noise"])
            body, truth = payload(manifest["model"], c["kind"], c["seed"], rows, c["noise"], c["pad"])
            if digest(body) != c["payload_sha256"]:
                raise ValueError("case hash mismatch")
            started = time.monotonic()
            response, error, valid, calls = None, None, False, 0
            try:
                response = post(args.url, "/v1/messages", body)
                usage = response["usage"]
                consumed = usage["input_tokens"] + usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                if consumed != c["input_tokens"]:
                    raise ValueError(f"engine reports {consumed} prompt tokens; expected {c['input_tokens']}")
                valid, calls = scored(response, c["kind"], truth)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                error = str(exc)
            row = {"case": c, "config": config, "correct": valid, "response": response, "error": error,
                   "seconds": time.monotonic() - started, "tool_calls": calls}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(c["id"], "ok" if valid else "failed", flush=True)


def correct_inside_json_fence(row):
    case = row["case"]
    if row["correct"] or row["error"] or case["kind"] == "tool":
        return False
    blocks = row["response"]["content"]
    if any(b["type"] != "text" for b in blocks):
        return False
    lines = "".join(b["text"] for b in blocks).strip().splitlines()
    fence = "```"
    if len(lines) < 3 or lines[0] not in (fence, fence + "json") or lines[-1] != fence:
        return False
    inner = {"content": [{"type": "text", "text": "\n".join(lines[1:-1])}]}
    truth = response_case(case["kind"], case["seed"])[2]
    return scored(inner, case["kind"], truth)[0]


def correct_first_object(row):
    case = row["case"]
    if row["error"] or case["kind"] == "tool":
        return False
    text = "".join(b["text"] for b in row["response"]["content"] if b["type"] == "text")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    except ValueError:
        return False
    truth = response_case(case["kind"], case["seed"])[2]
    return digest(obj) == digest(truth)


def report(args):
    expected = {f"{c}/{k}/{s}" for c, k, s in itertools.product(CONTEXTS, KINDS, SEEDS)}
    precision = getattr(args, "precision", False)
    labels = ("f16", "q8") if precision else ("T1", "T2", "T3")
    varying = {"kv"} if precision else {"mode", "adapter_revision", "adapter_sha256"}
    runs = {}
    for path in args.results:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        if not rows:
            raise ValueError("empty result file")
        by_id = {r["case"]["id"]: r for r in rows}
        config = rows[0]["config"]
        if precision and config["mode"] != "T3":
            raise ValueError("the precision comparison requires T3 in both arms")
        label = config.get("kv") if precision else config["mode"]
        if label in runs or set(by_id) != expected or len(rows) != len(expected):
            raise ValueError("duplicate arm or incomplete task set")
        if any(r["config"] != config for r in rows):
            raise ValueError("mixed provenance within a run")
        runs[label] = by_id
    if set(runs) != set(labels):
        raise ValueError(f"expected all arms: {labels}")
    control = runs[labels[0]]
    output = []
    for label in labels:
        for key, row in runs[label].items():
            ref = control[key]
            current_config = {k: v for k, v in row["config"].items() if k not in varying}
            control_config = {k: v for k, v in ref["config"].items() if k not in varying}
            if row["case"] != ref["case"] or current_config != control_config:
                raise ValueError("unpaired cases or inconsistent engine provenance and runtime settings")
        for c in CONTEXTS:
            for kind in (*KINDS, "all"):
                arm = [r for r in runs[label].values() if r["case"]["context"] == c and
                       (kind == "all" or r["case"]["kind"] == kind)]
                changes = [int(r["correct"]) - int(control[r["case"]["id"]]["correct"]) for r in arm]
                rng = random.Random(471)
                boot = sorted(statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(2000))
                correct = sum(r["correct"] for r in arm)
                duration = sum(r["seconds"] for r in arm)
                fenced_correct = sum(correct_inside_json_fence(r) for r in arm)
                output.append({"correct_inside_json_fence_only": fenced_correct, "mode": arm[0]["config"]["mode"], "kv": arm[0]["config"].get("kv"),
                               "config": arm[0]["config"], "request_max_tokens": BUDGET,
                               "cases_sha256": digest(sorted((r["case"]["id"], r["case"]["payload_sha256"]) for r in arm)),
                               "correct_first_object": sum(correct_first_object(r) for r in arm),
                               "first_object_cases": sum(r["case"]["kind"] != "tool" for r in arm),
                               "control": labels[0], "context": c, "workload": kind, "cases": len(arm),
                               "correct": correct, "infrastructure_errors": sum(r["error"] is not None for r in arm),
                               "accuracy": correct / len(arm), "paired_delta": statistics.mean(changes),
                               "paired_gains": changes.count(1), "paired_losses": changes.count(-1),
                               "paired_bootstrap_95pct": [boot[49], boot[1949]],
                               "stopped_at_token_limit": sum((r["response"] or {}).get("stop_reason") == "max_tokens" for r in arm),
                               "output_tokens": sum((r["response"] or {}).get("usage", {}).get("output_tokens", 0) for r in arm),
                               "tool_calls": sum(r["tool_calls"] for r in arm), "seconds": duration,
                               "successful_per_hour": 3600 * correct / duration if duration else None})
    emit(args.output, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cases", required=True)
    p.set_defaults(fn=prepare)
    p = sub.add_parser("run")
    for arg in ("--url", "--config", "--cases", "--output"):
        p.add_argument(arg, required=True)
    p.set_defaults(fn=run)
    p = sub.add_parser("report")
    p.add_argument("results", nargs=3)
    p.add_argument("--output", required=True)
    p.set_defaults(fn=report)
    p = sub.add_parser("compare-kv", help="pair fixed T3 F16 and Q8 results")
    p.add_argument("results", nargs=2)
    p.add_argument("--output", required=True)
    p.set_defaults(fn=report, precision=True)
    options = cli.parse_args()
    options.fn(options)
