import argparse
import ast
import copy
import hashlib
import json
import operator
import time
import urllib.parse
import urllib.request
from pathlib import Path

# Each task is generated locally. No model output is executed.
ARITHMETIC = [
    ('subtotal', 'Return price times quantity.', ('price', 'quantity'), 'price * quantity', [(2, 3), (0, 9), (-2, 4), (7, 8)]),
    ('remainder', 'Return total minus spent.', ('total', 'spent'), 'total - spent', [(9, 4), (0, 0), (2, 7), (-1, -3)]),
    ('rectangle', 'Return width times height.', ('width', 'height'), 'width * height', [(2, 5), (0, 9), (3, 7), (-1, 6)]),
    ('offset', 'Return coordinate plus offset.', ('coordinate', 'offset'), 'coordinate + offset', [(1, 2), (-2, 7), (0, 0), (8, -5)]),
    ('net', 'Return gross minus fee.', ('gross', 'fee'), 'gross - fee', [(19, 4), (5, 5), (0, 3), (-4, 2)]),
    ('tripled', 'Return the value multiplied by three.', ('value',), 'value * 3', [(0,), (1,), (-4,), (9,)]),
    ('average_pair_sum', 'Return the sum of left and right.', ('left', 'right'), 'left + right', [(2, 9), (-2, 2), (0, 5), (11, -7)]),
    ('volume', 'Return width times height times depth.', ('width', 'height', 'depth'), 'width * height * depth', [(2, 3, 4), (0, 4, 8), (-1, 2, 3), (3, 2, 5)]),
]
INTERFACES = [
    ('billing', 'price,quantity', 'total', 'checkout'),
    ('inventory', 'sku,count', 'available', 'stock'),
    ('shipping', 'weight,zone', 'cost', 'delivery'),
    ('identity', 'user,role', 'allowed', 'access'),
]
TESTS = [
    ('add', 'add(a, b)', 'a + b', 'a - b', [(1, 2), (4, 3), (0, 1)]),
    ('multiply', 'multiply(a, b)', 'a * b', 'a + b', [(2, 3), (0, 4), (-2, 4)]),
    ('discount', 'discount(a, b)', 'a - b', 'a + b', [(10, 3), (4, 2), (5, 0)]),
    ('double', 'double(a)', 'a * 2', 'a + 2', [(3,), (0,), (-1,)]),
]
SECURITY = [
    ('storage', {'public_read': False, 'write_role': 'editor'}, {'public_read': True, 'write_role': 'editor'}, 'Disable anonymous reads while retaining editor writes.'),
    ('service', {'allow_guest': False, 'minimum_role': 'reader'}, {'allow_guest': True, 'minimum_role': 'reader'}, 'Disable guest access while retaining reader access.'),
    ('audit', {'logging': True, 'log_secrets': False}, {'logging': True, 'log_secrets': True}, 'Keep audit logging enabled and prevent secret values from being logged.'),
    ('backup', {'encrypted': True, 'reader_role': 'backup'}, {'encrypted': False, 'reader_role': 'backup'}, 'Enable encryption while retaining the backup reader role.'),
]


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def json_text(value):
    return json.dumps(value, sort_keys=True, indent=2) + '\n'


def tasks():
    result = []
    for name, description, args, expr, cases in ARITHMETIC:
        signature = ', '.join(args)
        path = f'lib/{name}.py'
        golden = f'def {name}({signature}):\n    return {expr}\n'
        category = 'refactoring and bug repair' if name in ('tripled', 'average_pair_sum') else 'bug diagnosis and code repair'
        result.append({'id': 'repair_' + name, 'category': category,
            'prompt': f'Find, refactor and repair the function in the virtual repository. {description} Keep its function name and arguments. Read its file before editing.',
            'files': {path: f'def {name}({signature}):\n    return 0\n', 'README.md': 'Application library. Source lives in lib/.\n'},
            'path': path, 'kind': 'arithmetic', 'name': name, 'args': args, 'expr': expr, 'cases': cases, 'golden': golden})
    for service, args, response, client in INTERFACES:
        api = f'contracts/{service}.json'
        use = f'clients/{client}.json'
        correct_api = {'arguments': args.split(','), 'response': response}
        correct_client = {'service': service, 'arguments': args.split(','), 'response': response}
        result.append({'id': 'interface_' + service, 'category': 'multi-file interface repair',
            'prompt': f'The {service} contract and {client} client disagree. Both must use arguments {args} in that order and response {response}. Find and edit both JSON files. Read both before editing.',
            'files': {api: json_text({'arguments': args.split(',')[::-1], 'response': response}), use: json_text({'service': service, 'arguments': args.split(','), 'response': 'result'}), 'README.md': 'Contracts and clients live in separate folders.\n'},
            'kind': 'json_pair', 'expected': {api: correct_api, use: correct_client}, 'golden': {api: json_text(correct_api), use: json_text(correct_client)}})
    for name, signature, good, mutant, cases in TESTS:
        path = f'tests/{name}.json'
        source = f'lib/{name}.py'
        # The target and mutant are fixed fixture expressions evaluated by the safe interpreter.
        result.append({'id': 'tests_' + name, 'category': 'test generation and mutant detection',
            'prompt': f'Inspect {source}. Replace {path} with a JSON array of test cases. Each case must have "input" as an integer array and "expected" as an integer. Include at least one valid case that rejects the mutant formula {mutant}. Read the source before editing.',
            'files': {source: f'def {signature}:\n    return {good}\n', path: '[]\n', 'README.md': 'JSON test cases are stored under tests/.\n'},
            'path': path, 'source': source, 'kind': 'tests', 'name': name, 'args': tuple(['a'] if name == 'double' else ['a', 'b']), 'expr': good, 'mutant': mutant, 'cases': cases,
            'golden': json_text([{'input': list(values), 'expected': safe_expr(good, dict(zip(['a','b'], values)))} for values in cases])})
    for name, correct, broken, desc in SECURITY:
        path = f'config/{name}.json'
        result.append({'id': 'security_' + name, 'category': 'defensive configuration review',
            'prompt': f'Review {path} against the policy in POLICY.md and fix it. {desc} Read the policy and the configuration before editing.',
            'files': {path: json_text(broken), 'POLICY.md': desc + '\n', 'README.md': 'This repository contains a synthetic access policy.\n'},
            'kind': 'json_pair', 'expected': {path: correct}, 'golden': {path: json_text(correct)}, 'extra_read': 'POLICY.md'})
    return result


BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def safe_node(node, variables):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000000:
        return node.value
    if isinstance(node, ast.Name) and node.id in variables:
        return variables[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -safe_node(node.operand, variables)
    if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
        value = BINOPS[type(node.op)](safe_node(node.left, variables), safe_node(node.right, variables))
        if abs(value) > 1000000000:
            raise ValueError('Expression result too large')
        return value
    raise ValueError('Unsupported expression')


def safe_expr(text, variables):
    if len(text) > 1000:
        raise ValueError('Expression too long')
    return safe_node(ast.parse(text, mode='eval').body, variables)


def grade(task, files, reads):
    try:
        if task['kind'] == 'arithmetic':
            if task['path'] not in reads:
                return False
            tree = ast.parse(files[task['path']])
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
                return False
            fn = tree.body[0]
            if fn.name != task['name'] or fn.decorator_list or fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs or [x.arg for x in fn.args.args] != list(task['args']) or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
                return False
            return all(safe_node(fn.body[0].value, dict(zip(task['args'], vals))) == safe_expr(task['expr'], dict(zip(task['args'], vals))) for vals in task['cases'])
        if task['kind'] == 'json_pair':
            required = set(task['expected']) | ({task['extra_read']} if task.get('extra_read') else set())
            return required.issubset(reads) and all(json_text(json.loads(files[path])) == json_text(value) for path, value in task['expected'].items())
        if task['source'] not in reads:
            return False
        rows = json.loads(files[task['path']])
        if not isinstance(rows, list) or not 1 <= len(rows) <= 30:
            return False
        kills = False
        for row in rows:
            if not isinstance(row, dict) or set(row) != {'input', 'expected'} or not isinstance(row['input'], list) or len(row['input']) != len(task['args']) or any(type(v) is not int or abs(v) > 1000 for v in row['input']) or type(row['expected']) is not int:
                return False
            variables = dict(zip(task['args'], row['input']))
            if row['expected'] != safe_expr(task['expr'], variables):
                return False
            kills |= row['expected'] != safe_expr(task['mutant'], variables)
        return kills
    except (ValueError, KeyError, SyntaxError, TypeError, RecursionError):
        return False


def tool_call(name, args, files, reads):
    if not isinstance(args, dict):
        raise ValueError('arguments must be an object')
    if name == 'list_files' and args == {}:
        return sorted(files)
    if name == 'read_file' and set(args) == {'path'} and isinstance(args['path'], str) and args['path'] in files:
        reads.add(args['path'])
        return files[args['path']]
    if name == 'edit_file' and set(args) == {'path', 'content'} and isinstance(args['path'], str) and args['path'] in files and isinstance(args['content'], str) and len(args['content']) <= 8192:
        files[args['path']] = args['content']
        return 'ok'
    if name == 'submit' and args == {}:
        return 'submitted'
    raise ValueError('invalid tool name or arguments')


TOOLS = [
    {'type':'function','function':{'name':'list_files','description':'List virtual repository files','parameters':{'type':'object','properties':{},'additionalProperties':False}}},
    {'type':'function','function':{'name':'read_file','description':'Read a virtual file','parameters':{'type':'object','properties':{'path':{'type':'string'}},'required':['path'],'additionalProperties':False}}},
    {'type':'function','function':{'name':'edit_file','description':'Replace an existing virtual file','parameters':{'type':'object','properties':{'path':{'type':'string'},'content':{'type':'string'}},'required':['path','content'],'additionalProperties':False}}},
    {'type':'function','function':{'name':'submit','description':'Submit the virtual repository for grading','parameters':{'type':'object','properties':{},'additionalProperties':False}}},
]

SYSTEM = 'Use the provided tools to inspect and modify only this virtual repository. Submit when finished.'


def self_test():
    suite = tasks()
    assert len(suite) == 20 and len({t['id'] for t in suite}) == 20
    for task in suite:
        files = copy.deepcopy(task['files'])
        reads = set(files)
        assert not grade(task, files, reads), task['id']
        golden = task['golden'] if isinstance(task['golden'], dict) else {task['path']:task['golden']}
        files.update(golden)
        assert grade(task, files, reads), task['id']
        assert not grade(task, files, set()), task['id']
        for path, value in task.get('expected', {}).items():
            for key, field in value.items():
                if isinstance(field, bool):
                    wrong = dict(files)
                    wrong[path] = json_text(dict(value, **{key: int(field)}))
                    assert not grade(task, wrong, reads), task['id']
    for name, args in [('read_file', {'path':'../../secret'}), ('edit_file', {'path':'../x','content':'x'}), ('submit', {'x':1}), ('shell', {}), ('list_files', {'x':1})]:
        try:
            tool_call(name, args, {'x':'y'}, set())
        except ValueError:
            continue
        raise AssertionError(f'Accepted invalid tool {name}')
    print('20 fixtures fail initially and pass with golden edits; invalid tools rejected')


def run(args):
    parsed = urllib.parse.urlparse(args.url)
    if parsed.scheme != 'http' or parsed.hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('Use an explicitly selected local HTTP server')
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    required = ('mode','engine_revision','engine_sha256','model_revision','model_sha256','adapter_revision','adapter_sha256','chat_template_sha256','model_name','max_tokens')
    if any(key not in config for key in required) or config['mode'] not in ('T1','T2','T3') or not isinstance(config['max_tokens'], int) or config['max_tokens'] <= 0:
        raise ValueError('Invalid configuration')
    if config['mode'] == 'T1' and (config['adapter_revision'] or config['adapter_sha256']):
        raise ValueError('T1 must not specify adapter provenance')
    if config['mode'] != 'T1' and (not config['adapter_revision'] or not config['adapter_sha256']):
        raise ValueError('Loop mode needs adapter provenance')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / (config['mode'] + '.agentic.jsonl')
    manifest = output / (config['mode'] + '.agentic.manifest.json')
    if target.exists() or manifest.exists():
        raise FileExistsError('Output already exists')
    suite = tasks()
    suite_hash = digest(json.dumps(suite, sort_keys=True))
    manifest.write_text(json.dumps(dict(config, suite_sha256=suite_hash, tools_sha256=digest(json.dumps(TOOLS, sort_keys=True)),
                                        system_sha256=digest(SYSTEM), temperature=0, top_p=1, max_tool_turns=args.max_turns), indent=2), encoding='utf-8')
    with target.open('x', encoding='utf-8') as sink:
        for task in suite:
            files = copy.deepcopy(task['files'])
            reads = set()
            messages = [{'role':'system','content':SYSTEM},{'role':'user','content':task['prompt']}]
            start = time.perf_counter()
            calls = 0
            failures = 0
            submitted = False
            error = None
            usage = []
            responses = []
            try:
                for _ in range(args.max_turns):
                    payload = {'model':config['model_name'],'messages':messages,'tools':TOOLS,'temperature':0,'top_p':1,'max_tokens':config['max_tokens'],'stream':False}
                    request = urllib.request.Request(args.url.rstrip('/') + '/v1/chat/completions', json.dumps(payload).encode(), {'Content-Type':'application/json'})
                    with urllib.request.urlopen(request, timeout=args.timeout) as response:
                        reply = json.load(response)
                    responses.append(reply)
                    usage.append(reply.get('usage'))
                    message = reply['choices'][0]['message']
                    messages.append(message)
                    if not message.get('tool_calls'):
                        error = 'No tool calls in model response'
                        break
                    for call in message['tool_calls']:
                        calls += 1
                        name = call['function']['name']
                        try:
                            arguments = json.loads(call['function']['arguments'])
                            outcome = tool_call(name, arguments, files, reads)
                        except (ValueError, KeyError, TypeError) as exc:
                            failures += 1
                            outcome = {'error':str(exc)}
                        messages.append({'role':'tool','tool_call_id':call['id'],'content':json.dumps(outcome)})
                        if name == 'submit' and outcome == 'submitted':
                            submitted = True
                            break
                    if submitted:
                        break
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            record = {'task_id':task['id'],'category':task['category'],'prompt':task['prompt'],'prompt_sha256':digest(task['prompt']), 'initial_files_sha256':digest(json.dumps(task['files'],sort_keys=True)), 'messages':messages,'responses':responses,'final_files':files,'tool_calls':calls,'tool_failures':failures,'submitted':submitted,'passed':submitted and grade(task,files,reads),'elapsed_seconds':time.perf_counter()-start,'usage':usage,'error':error}
            sink.write(json.dumps(record,ensure_ascii=False)+'\n')
            sink.flush()
            print(config['mode'], task['id'], 'pass' if record['passed'] else 'fail', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--url')
    parser.add_argument('--config')
    parser.add_argument('--output')
    parser.add_argument('--timeout',type=float,default=600)
    parser.add_argument('--max-turns',type=int,default=20)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.url or not args.config or not args.output or args.max_turns < 1:
        parser.error('--url, --config, --output and positive --max-turns required')
    else:
        run(args)


if __name__ == '__main__':
    main()
