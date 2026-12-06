import ast
import argparse
import math
import gzip
import hashlib
import json
import platform
import random
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_SHA256 = '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101'
EVALPLUS_REVISION = '26d6d00bb1fd0fa37f39c99d5290da67891d1c5e'
INSTRUCTION = 'Complete the following Python function. Return the complete executable Python source code only, including the original function signature and imports. Do not use Markdown.\n\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_tasks(path):
    raw = Path(path).read_bytes()
    if sha(raw) != DATA_SHA256:
        raise ValueError('Dataset SHA-256 does not match pinned HumanEval+ v0.1.10')
    tasks = [json.loads(line) for line in gzip.decompress(raw).splitlines() if line]
    if len(tasks) != 164 or len({t['task_id'] for t in tasks}) != 164:
        raise ValueError('Expected all 164 distinct HumanEval+ tasks')
    return sorted(tasks, key=lambda t: int(t['task_id'].split('/')[-1]))


def collect(args):
    parsed = urllib.parse.urlparse(args.url)
    if parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Use an explicitly selected local HTTP server')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    required = ('mode', 'engine_revision', 'engine_sha256', 'model_revision', 'model_sha256', 'adapter_revision', 'adapter_sha256', 'chat_template_sha256', 'model_name', 'max_tokens')
    if any(key not in config for key in required) or config['mode'] not in ('T1', 'T2', 'T3'):
        raise ValueError('Missing required provenance or invalid mode')
    if config['mode'] != 'T1' and (not config['adapter_revision'] or not config['adapter_sha256']):
        raise ValueError('Loop modes require adapter provenance')
    if config['mode'] == 'T1' and (config['adapter_revision'] or config['adapter_sha256']):
        raise ValueError('T1 must not specify adapter provenance')
    if not isinstance(config['max_tokens'], int) or config['max_tokens'] <= 0:
        raise ValueError('max_tokens must be a positive integer')
    tasks = load_tasks(args.dataset)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    samples_path = out / (config['mode'] + '.jsonl')
    records_path = out / (config['mode'] + '.records.jsonl')
    manifest_path = out / (config['mode'] + '.manifest.json')
    if any(p.exists() for p in (samples_path, records_path, manifest_path)):
        raise FileExistsError('Output already exists; choose another directory')
    manifest = dict(config, dataset_sha256=DATA_SHA256, dataset_version='v0.1.10', evalplus_revision=EVALPLUS_REVISION, instruction=INSTRUCTION, temperature=0, top_p=1, retries=0)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with samples_path.open('x', encoding='utf-8') as samples, records_path.open('x', encoding='utf-8') as records:
        for task in tasks:
            prompt = INSTRUCTION + task['prompt']
            payload = {'model': config['model_name'], 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'top_p': 1, 'max_tokens': config['max_tokens'], 'stream': False}
            request = urllib.request.Request(args.url.rstrip('/') + '/v1/chat/completions', json.dumps(payload).encode(), {'Content-Type': 'application/json'})
            start = time.perf_counter()
            error = None
            response = None
            tool_calls = None
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as r:
                    response = json.load(r)
                message = response['choices'][0]['message']
                calls = message.get('tool_calls') or []
                if not isinstance(calls, list):
                    raise ValueError('Response tool_calls is not a list')
                tool_calls = len(calls)
                content = message['content']
                if not isinstance(content, str):
                    raise ValueError('Response content is not text')
            except Exception as exc:
                content = ''
                error = f'{type(exc).__name__}: {exc}'
            elapsed = time.perf_counter() - start
            sample = {'task_id': task['task_id'], 'solution': content}
            record = {'task_id': task['task_id'], 'prompt_sha256': sha(prompt.encode()), 'elapsed_seconds': elapsed, 'response': response, 'tool_calls': tool_calls, 'error': error}
            samples.write(json.dumps(sample, ensure_ascii=False) + '\n')
            records.write(json.dumps(record, ensure_ascii=False) + '\n')
            samples.flush()
            records.flush()
            print(config['mode'], task['task_id'], 'error' if error else 'ok', flush=True)


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def syntax_valid(solution, error, *, bytecode=False):
    if error or not solution.strip():
        return False
    try:
        if bytecode:
            compile(solution, '<submission>', 'exec', dont_inherit=True)
        else:
            ast.parse(solution)
        return True
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False


def budget_metrics(ids, attempts, budgets, passed):
    successes = attempted = failed = retries = exhausted = timed_out = 0
    spent_total = 0.0
    token_total = 0
    tokens_known = True
    tool_total = 0
    tools_known = True
    successful_times = []
    for key in ids:
        budget = budgets[key]
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("Invalid wall-clock budget")
        spent = 0.0
        won = False
        consumed_all = True
        for index, (_, records, results) in enumerate(attempts):
            remaining = budget - spent
            if remaining <= 0:
                consumed_all = False
                break
            record = records[key]
            duration = record['elapsed_seconds']
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError('Invalid retry timing')
            attempted += 1
            retries += int(index > 0)
            if duration > remaining:
                spent += remaining
                timed_out += 1
                failed += 1
                tokens_known = False
                tools_known = False
                consumed_all = False
                break
            spent += duration
            response = record.get('response')
            tokens = response.get('usage', {}).get('completion_tokens') if response else None
            if type(tokens) is int and tokens >= 0:
                token_total += tokens
            else:
                tokens_known = False
            calls = record.get('tool_calls')
            if type(calls) is int and calls >= 0:
                tool_total += calls
            else:
                tools_known = False
            if not record['error'] and passed(results[key]):
                successes += 1
                successful_times.append(spent)
                won = True
                consumed_all = False
                break
            failed += 1
        if not won and consumed_all and spent < budget:
            exhausted += 1
        spent_total += spent
    return {'successful_tasks': successes, 'n': len(ids), 'attempted': attempted,
            'failed_attempts': failed, 'retries_used': retries, 'timed_out_attempts': timed_out,
            'tasks_exhausted_attempts': exhausted, 'spent_seconds': spent_total,
            'successful_tasks_per_hour': successes * 3600 / spent_total if spent_total else None,
            'median_success_seconds': statistics.median(successful_times) if successful_times else None,
            'tokens_per_successful_solution': token_total / successes if successes and tokens_known else None,
            'tool_calls_per_successful_solution': tool_total / successes if successes and tools_known else None}


def report(args):
    root = Path(args.directory)
    modes = ('T1', 'T2') if args.t1_t2_only else ('T1', 'T2', 'T3')
    runs = {}
    varied = {'mode', 'adapter_revision', 'adapter_sha256'}
    for mode in modes:
        manifest = json.loads((root / (mode + '.manifest.json')).read_text(encoding='utf-8'))
        records = read_lines(root / (mode + '.records.jsonl'))
        samples = read_lines(root / (mode + '.jsonl'))
        official = json.loads((root / (mode + '.eval_results.json')).read_text(encoding='utf-8'))
        if official.get('hash') != 'fe585eb4df8c88d844eeb463ea4d0302':
            raise ValueError(f'{mode}: official dataset hash mismatch')
        result = official['eval']
        if manifest['mode'] != mode or len(records) != 164 or len(samples) != 164 or len(result) != 164:
            raise ValueError(f'{mode}: expected 164 records, samples and official results')
        rec = {x['task_id']: x for x in records}
        sample = {x['task_id']: x for x in samples}
        if len(rec) != 164 or len(sample) != 164 or set(rec) != set(result) or set(sample) != set(result):
            raise ValueError(f'{mode}: task IDs differ or repeat')
        if any(len(v) != 1 or v[0]['solution'] != sample[k]['solution'] for k, v in result.items()):
            raise ValueError('Expected one official result per task and matching solutions')
        for key in rec:
            item = rec[key]
            if item['elapsed_seconds'] <= 0 or (item['error'] and sample[key]['solution'] != ''):
                raise ValueError('Invalid timing or failed request sample')
            if not item['error'] and item['response']['choices'][0]['message']['content'] != sample[key]['solution']:
                raise ValueError('Sample does not match recorded response')
        runs[mode] = (manifest, rec, result)
    baseline = runs['T1'][0]
    for mode in modes[1:]:
        manifest, rec, _ = runs[mode]
        if {k: v for k, v in manifest.items() if k not in varied} != {k: v for k, v in baseline.items() if k not in varied}:
            raise ValueError(f'{mode}: settings or provenance differ from T1')
        if set(rec) != set(runs['T1'][1]) or any(rec[k]['prompt_sha256'] != runs['T1'][1][k]['prompt_sha256'] for k in rec):
            raise ValueError(f'{mode}: prompts differ from T1')
    ids = sorted(runs['T1'][1])
    passed = lambda result: result[0]['base_status'] == 'pass' and result[0]['plus_status'] == 'pass'
    summary = {}
    for mode in modes:
        _, rec, result = runs[mode]
        success = [passed(result[k]) and not rec[k]['error'] for k in ids]
        durations = [rec[k]['elapsed_seconds'] for k in ids]
        success_times = [rec[k]['elapsed_seconds'] for k, ok in zip(ids, success) if ok]
        token_counts = [rec[k]['response'].get('usage', {}).get('completion_tokens') if rec[k]['response'] else None for k in ids]
        parse_count = sum(syntax_valid(result[k][0]['solution'], rec[k]['error']) for k in ids)
        tokens = sum(token_counts) if all(type(x) is int and x >= 0 for x in token_counts) else None
        summary[mode] = {'n':len(ids), 'pass_at_1':sum(success)/len(ids), 'successes':sum(success), 'attempted':len(ids), 'failed_attempts':len(ids)-sum(success), 'python_parse_valid':parse_count, 'errors':sum(bool(rec[k]['error']) for k in ids), 'total_seconds':sum(durations), 'successful_tasks_per_hour':sum(success)*3600/sum(durations), 'median_success_seconds':statistics.median(success_times) if success_times else None, 'completion_tokens':tokens, 'tokens_per_successful_solution':tokens/sum(success) if tokens is not None and sum(success) else None}
        summary[mode]['python_compile_valid'] = sum(syntax_valid(result[k][0]['solution'], rec[k]['error'], bytecode=True) for k in ids)
        summary[mode]['official_base_tests_passed'] = sum(result[k][0]['base_status'] == 'pass' and not rec[k]['error'] for k in ids)
        summary[mode]['official_plus_tests_passed'] = sum(result[k][0]['plus_status'] == 'pass' and not rec[k]['error'] for k in ids)
    rng = random.Random(20261205)
    diffs = {}
    for mode in modes[1:]:
        values = [int(passed(runs[mode][2][k]) and not runs[mode][1][k]['error']) - int(passed(runs['T1'][2][k]) and not runs['T1'][1][k]['error']) for k in ids]
        draws = sorted(sum(rng.choice(values) for _ in ids)/len(ids) for _ in range(5000))
        diffs[mode] = {'difference':sum(values)/len(values), 'paired_bootstrap_95_ci':[draws[125], draws[4874]], 'bootstrap_samples':5000, 'seed':20261205}
    retry_summary = None
    if args.retry_directory:
        attempts = [runs['T1']]
        for retry in args.retry_directory:
            directory = Path(retry)
            manifest = json.loads((directory / 'T1.manifest.json').read_text(encoding='utf-8'))
            records = read_lines(directory / 'T1.records.jsonl')
            samples = read_lines(directory / 'T1.jsonl')
            official = json.loads((directory / 'T1.eval_results.json').read_text(encoding='utf-8'))
            rec = {row['task_id']: row for row in records}
            sample = {row['task_id']: row for row in samples}
            result = official['eval']
            if manifest != baseline:
                raise ValueError('Retry settings or provenance differ from T1')
            if official.get('hash') != 'fe585eb4df8c88d844eeb463ea4d0302' or len(records) != 164 or len(samples) != 164 or set(rec) != set(ids) or set(sample) != set(ids) or set(result) != set(ids):
                raise ValueError('Retry tasks or dataset differ')
            if any(rec[k]['prompt_sha256'] != runs['T1'][1][k]['prompt_sha256'] or len(result[k]) != 1 or result[k][0]['solution'] != sample[k]['solution'] for k in ids):
                raise ValueError('Retry prompts or scored solutions differ')
            attempts.append((manifest, rec, result))
        retry_summary = {}
        for mode in modes[1:]:
            budgets = {key: runs[mode][1][key]['elapsed_seconds'] for key in ids}
            retry_summary[mode] = dict(budget_metrics(ids, attempts, budgets, passed), budget_source=mode)
    output = {'modes':summary, 'paired_difference_vs_T1':diffs, 'equivalent_budget_retries':retry_summary, 'retry_note':'Greedy retries may repeat results. Attempts exceeding the remaining budget are charged until the deadline and counted as failed.'}
    output['provenance'] = {mode: runs[mode][0] for mode in modes}
    output['syntax_compiler_python'] = platform.python_version()
    target = root / 'paired-summary.json'
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('collect')
    run.add_argument('--dataset', required=True)
    run.add_argument('--config', required=True)
    run.add_argument('--url', required=True, help='Local server base URL')
    run.add_argument('--output', required=True)
    run.add_argument('--timeout', type=float, default=600)
    summary = sub.add_parser('report')
    summary.add_argument('--directory', required=True)
    summary.add_argument('--t1-t2-only', action='store_true', help='Compare T1 and T2 without requiring T3 samples')
    summary.add_argument('--retry-directory', action='append', default=[])
    args = parser.parse_args()
    (collect if args.command == 'collect' else report)(args)


if __name__ == '__main__':
    main()
