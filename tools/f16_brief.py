#!/usr/bin/env python3
"""F16-B0: parse and validate the machine-readable block of a ticket brief (b0-spec §5.1).

A brief is `.scratch/f16/briefs/<id>.md`: free text for the writer plus exactly one fenced block whose info string is
`json f16-brief`, holding one JSON object:

  {
    "ticket": "06", "wave": 6, "base": "<40-hex sha of phase/f16>",
    "allow": ["src/renderer/scene_store.cpp", ...],                 # files the writer may edit (repo-relative)
    "allow_section": [{"file": "...", "marker": "..."}],            # regions between `// <marker> begin|end` lines
    "allow_test_change": [{"file": "...", "lines": "159-165", "reason": "..."}],
    "deferred_to_merge": [{"tests": ["..."], "reason": "..."}],
    "base_red": ["..."],                                            # test ids red at the base (base-ready.json)
    "red": {"kind": "cpu", "tests": ["..."]} | {"kind": "gpu", "reason": "..."},
    "tests": ["..."],                                               # tests that must be listed and executed
    "layout_map": [{"from": "src/app/engine.cpp:2527", "to": "src/app/engine_f16_oit.cpp"}],
    "gates": [{"id": "OIT-1", "cmd": ["..."], "expect_exit": 0, "expect_regex": "...", "artifacts": ["..."],
               "weight": 2, "timeout": 600,
               "control": {"cmd": ["..."], "expect": "fail", "expect_regex": "..."}}]
  }

Reading from the phase branch (`--from-phase ID`) is how the binding checks read a brief: never from a writer's slot.

  python3 -I tools/f16_brief.py validate FILE|--from-phase ID [--repo DIR] [--phase NAME]
  python3 -I tools/f16_brief.py get KEY FILE|--from-phase ID [--repo DIR] [--phase NAME] # prints the JSON value of KEY
  python3 -I tools/f16_brief.py --self-test
"""
import argparse
import json
import re
import subprocess
import sys

FENCE = re.compile(r'^```json f16-brief[ \t]*\n(.*?)^```[ \t]*$', re.S | re.M)
TICKET = re.compile(r'^(B0|\d\d[a-z]?\d?)$')
SHA = re.compile(r'^[0-9a-f]{40}$')
LINES = re.compile(r'^\d+(-\d+)?$')
KNOWN = {'ticket', 'wave', 'base', 'allow', 'allow_section', 'allow_test_change', 'deferred_to_merge', 'base_red', 'red',
         'tests', 'layout_map', 'gates'}


class BriefError(ValueError):
    pass


def _strings(value, where):
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise BriefError(f'{where} must be a list of non-empty strings')
    return value


def _repo_path(path, where):
    if path.startswith('/') or '..' in path.split('/') or path.startswith('.claude/'):
        raise BriefError(f'{where}: {path!r} must be a repo-relative path inside the worktree')
    return path


def validate(brief):
    if not isinstance(brief, dict):
        raise BriefError('the f16-brief block must be a JSON object')
    unknown = set(brief) - KNOWN
    if unknown:
        raise BriefError(f'unknown keys: {sorted(unknown)}')
    for key in ('ticket', 'wave', 'base', 'allow', 'red', 'tests', 'gates'):
        if key not in brief:
            raise BriefError(f'missing key {key!r}')
    if not isinstance(brief['ticket'], str) or not TICKET.match(brief['ticket']):
        raise BriefError(f'ticket {brief["ticket"]!r} is not a ticket id')
    if not isinstance(brief['wave'], int) or not 0 <= brief['wave'] <= 17:
        raise BriefError('wave must be an integer 0..17')
    if not isinstance(brief['base'], str) or not SHA.match(brief['base']):
        raise BriefError('base must be a full 40-hex commit sha')
    for path in _strings(brief['allow'], 'allow'):
        _repo_path(path, 'allow')
    for i, sec in enumerate(brief.get('allow_section', [])):
        if not isinstance(sec, dict) or set(sec) != {'file', 'marker'} or not all(isinstance(v, str) and v for v in sec.values()):
            raise BriefError(f'allow_section[{i}] needs exactly file and marker')
        _repo_path(sec['file'], f'allow_section[{i}]')
    for i, change in enumerate(brief.get('allow_test_change', [])):
        if not isinstance(change, dict) or set(change) != {'file', 'lines', 'reason'}:
            raise BriefError(f'allow_test_change[{i}] needs exactly file, lines, reason')
        if not LINES.match(str(change['lines'])) or not change['reason']:
            raise BriefError(f'allow_test_change[{i}]: lines "N" or "N-M" and a reason')
        _repo_path(change['file'], f'allow_test_change[{i}]')
    for i, item in enumerate(brief.get('deferred_to_merge', [])):
        if not isinstance(item, dict) or set(item) != {'tests', 'reason'} or not item['reason']:
            raise BriefError(f'deferred_to_merge[{i}] needs exactly tests and reason')
        _strings(item['tests'], f'deferred_to_merge[{i}].tests')
    _strings(brief.get('base_red', []), 'base_red') if brief.get('base_red') else None
    red = brief['red']
    if not isinstance(red, dict) or red.get('kind') not in ('cpu', 'gpu'):
        raise BriefError('red.kind must be "cpu" or "gpu"')
    if red['kind'] == 'cpu':
        _strings(red.get('tests'), 'red.tests')
    elif not red.get('reason'):
        raise BriefError('red.kind "gpu" needs a reason (the red is shown by Opus at merge)')
    _strings(brief['tests'], 'tests') if brief['tests'] else None
    for i, entry in enumerate(brief.get('layout_map', [])):
        if not isinstance(entry, dict) or set(entry) != {'from', 'to'}:
            raise BriefError(f'layout_map[{i}] needs exactly from and to')
        _repo_path(entry['to'], f'layout_map[{i}].to')
    if not isinstance(brief['gates'], list):
        raise BriefError('gates must be a list')
    seen = set()
    for i, gate in enumerate(brief['gates']):
        where = f'gates[{i}]'
        if not isinstance(gate, dict):
            raise BriefError(f'{where} must be an object')
        for key in ('id', 'cmd', 'expect_exit', 'control'):
            if key not in gate:
                raise BriefError(f'{where} missing {key!r}')
        if gate['id'] in seen:
            raise BriefError(f'{where}: duplicate gate id {gate["id"]!r}')
        seen.add(gate['id'])
        _strings(gate['cmd'], f'{where}.cmd')
        if not isinstance(gate['expect_exit'], int):
            raise BriefError(f'{where}.expect_exit must be an integer')
        if gate.get('weight', 2) not in (1, 2):
            raise BriefError(f'{where}.weight must be 1 (CPU) or 2 (GPU)')
        if 'expect_regex' in gate:
            re.compile(gate['expect_regex'])
        control = gate['control']
        if not isinstance(control, dict) or control.get('expect') != 'fail':
            raise BriefError(f'{where}.control must be an object with expect "fail" (every gate has a negative control)')
        _strings(control.get('cmd'), f'{where}.control.cmd')
        if 'expect_regex' not in control and 'expect_exit' not in control:
            raise BriefError(f'{where}.control must state why it fails: expect_regex and/or expect_exit (a crash must not count)')
        if 'expect_exit' in control and (not isinstance(control['expect_exit'], int) or control['expect_exit'] == 0):
            raise BriefError(f'{where}.control.expect_exit must be a non-zero integer')
        if 'expect_regex' in control:
            re.compile(control['expect_regex'])
        _no_zsh_modifier(gate['cmd'], f'{where}.cmd')
        _no_zsh_modifier(control['cmd'], f'{where}.control.cmd')
    return brief


# zsh applies history modifiers to an UNBRACED parameter: `$1:tools/x` expands as `${1:t}ools/x` (brief 25c, residue W9-R3).
ZSH_MODIFIER = re.compile(r'(?<!\\)\$(\d|[A-Za-z_][A-Za-z0-9_]*):[A-Za-z&]')


def _no_zsh_modifier(cmd, where):
    for arg in cmd:
        m = ZSH_MODIFIER.search(arg)
        if m:
            raise BriefError(f'{where}: {m.group(0)!r} is a zsh modifier on an unbraced parameter; write ${{{m.group(1)}}}:')


def parse_text(text):
    blocks = FENCE.findall(text)
    if len(blocks) != 1:
        raise BriefError(f'expected exactly one ```json f16-brief block, found {len(blocks)}')
    try:
        brief = json.loads(blocks[0])
    except json.JSONDecodeError as error:
        raise BriefError(f'invalid JSON in the f16-brief block: {error}') from None
    return validate(brief)


def read_from_phase(ticket, repo='.', branch='phase/f16', phase='f16'):
    path = f'{branch}:.scratch/{phase}/briefs/{ticket}.md'
    result = subprocess.run(['git', '-C', repo, 'show', path], capture_output=True, text=True)
    if result.returncode != 0:
        raise BriefError(f'cannot read {path}: {result.stderr.strip()}')
    brief = parse_text(result.stdout)
    if brief['ticket'] != ticket:
        raise BriefError(f'brief {path} declares ticket {brief["ticket"]!r}')
    return brief


def self_test():
    sha = 'a' * 40
    good = {'ticket': '06', 'wave': 6, 'base': sha, 'allow': ['src/renderer/scene_store.cpp'], 'red': {'kind': 'cpu', 'tests': ['t']},
            'tests': ['t'], 'gates': [{'id': 'G-1', 'cmd': ['true'], 'expect_exit': 0, 'control': {'cmd': ['false'], 'expect': 'fail', 'expect_exit': 1}}]}
    wrap = lambda obj: f'# Brief\n\ntext\n\n```json f16-brief\n{json.dumps(obj)}\n```\n'
    assert parse_text(wrap(good))['ticket'] == '06'
    braced = {**good, 'gates': [{**good['gates'][0], 'cmd': ['zsh', '-c', 'git show ${1}:tools/a.py; PATH=$PATH:/bin; echo \\$1:t']}]}
    assert parse_text(wrap(braced))['ticket'] == '06'
    bad_cases = {
        'no block': '# Brief\n',
        'two blocks': wrap(good) + wrap(good),
        'bad json': '```json f16-brief\n{oops}\n```\n',
        'unknown key': wrap({**good, 'extra': 1}),
        'short sha': wrap({**good, 'base': 'abc'}),
        'absolute allow': wrap({**good, 'allow': ['/etc/passwd']}),
        'parent allow': wrap({**good, 'allow': ['../x']}),
        'claude allow': wrap({**good, 'allow': ['.claude/settings.json']}),
        'gate without control': wrap({**good, 'gates': [{'id': 'G', 'cmd': ['true'], 'expect_exit': 0}]}),
        'control without a stated failure': wrap({**good, 'gates': [{'id': 'G', 'cmd': ['true'], 'expect_exit': 0, 'control': {'cmd': ['false'], 'expect': 'fail'}}]}),
        'control expecting exit 0': wrap({**good, 'gates': [{'id': 'G', 'cmd': ['true'], 'expect_exit': 0, 'control': {'cmd': ['false'], 'expect': 'fail', 'expect_exit': 0}}]}),
        'control that passes': wrap({**good, 'gates': [{'id': 'G', 'cmd': ['true'], 'expect_exit': 0, 'control': {'cmd': ['true'], 'expect': 'pass'}}]}),
        'duplicate gate': wrap({**good, 'gates': good['gates'] * 2}),
        'gpu red without reason': wrap({**good, 'red': {'kind': 'gpu'}}),
        'test change without reason': wrap({**good, 'allow_test_change': [{'file': 'tests/a.cpp', 'lines': '1-2', 'reason': ''}]}),
        'bad weight': wrap({**good, 'gates': [{**good['gates'][0], 'weight': 3}]}),
        'zsh modifier in a gate': wrap({**good, 'gates': [{**good['gates'][0], 'cmd': ['zsh', '-c', 'git show $1:tools/a.py']}]}),
        'zsh modifier in a control': wrap({**good, 'gates': [{**good['gates'][0], 'control': {
            'cmd': ['zsh', '-c', 'echo $base:h'], 'expect': 'fail', 'expect_exit': 1}}]}),
    }
    for name, text in bad_cases.items():
        try:
            parse_text(text)
        except BriefError:
            continue
        raise AssertionError(f'negative control accepted: {name}')
    print(f'f16_brief: valid brief accepted; {len(bad_cases)} malformed briefs rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('action', nargs='?', choices=('validate', 'get'))
    parser.add_argument('rest', nargs='*')
    parser.add_argument('--from-phase', metavar='ID')
    parser.add_argument('--repo', default='.')
    parser.add_argument('--phase', default='f16', metavar='NAME', help='with --from-phase: read phase/NAME:.scratch/NAME/briefs/ID.md')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        key = args.rest[0] if args.action == 'get' and args.rest else None
        files = args.rest[1:] if args.action == 'get' else args.rest
        if args.from_phase:
            brief = read_from_phase(args.from_phase, args.repo, f'phase/{args.phase}', args.phase)
        elif len(files) == 1:
            brief = parse_text(open(files[0], encoding='utf-8').read())
        else:
            parser.error('one brief file or --from-phase ID')
    except BriefError as error:
        print(f'f16_brief: {error}', file=sys.stderr)
        return 1
    if args.action == 'get':
        print(json.dumps(brief.get(key)))
    else:
        print(f'f16_brief: brief {brief["ticket"]} valid ({len(brief["gates"])} gates)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
