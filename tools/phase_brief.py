#!/usr/bin/env python3
"""F17 00a: the writer brief of one ticket, generated from the ticket file and a base commit.

  python3 -I tools/phase_brief.py render --phase f17 --ticket ID --base SHA [--repo DIR] [--writer-build DIR]
                                  [--reference-build DIR] [--debug-build DIR] [--out FILE]

The brief is the block format `tools/f16_brief.py` parses and `tools/f16_ticket_ready.py` reads (a fenced block with the
info string `json f16-brief`), preceded by free text for the writer: the ticket's anchors resolved at the base, the
resolved command placeholders and the ticket text (never its cold-read answer key). The standing writer rules are not
copied: the brief names `.scratch/<phase>/writer-rules.md` with its hash. Two renders of one ticket at one base are
byte-identical. Exit 0 written, 1 refused (anchor, gate, placeholder, probe, rules file), 2 usage or unknown ticket.

Module interface (imported by the tickets 00b and 09b): load_ticket, resolve_argv, resolve_anchor, brief_block, render.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TICKET_FENCE = re.compile(r'^```json plan-ticket[ \t]*\n(.*?)^```[ \t]*$', re.S | re.M)
ANSWER_KEY = '## Cold-read answer key'
EXCERPT_WIDTH = 160
NPY = ['uv', 'run', '--offline', '--no-project', '--python', '3.13', '--with', 'mitsuba==3.9.1', '--with', 'numpy', 'python', '-I']
LOCK_PREFIX = ['python3', '-I', 'tools/gpu_lock.py']
APP_PLACEHOLDERS = ('{APP}', '{APP_DEBUG}')
PLACEHOLDER_ORDER = ('{PY}', '{NPY}', '{TESTS}', '{SYNTAX}', '{ARGS}', '{APP}', '{APP_DEBUG}', '{OUT}', '{DEBUG_DIR}')
GPU_RED_REASON = 'no CPU test: the red is shown by the orchestrator at merge'


class Refused(ValueError):
    """The brief cannot be written for a reason in the ticket or the tree (exit 1)."""


class UsageProblem(Exception):
    """Wrong arguments or an unknown ticket (exit 2)."""


def load_ticket(path):
    """The plan-ticket object plus "file" (the path as given) and "body" (the text after the block, without the answer key)."""
    text = Path(path).read_text(encoding='utf-8')
    blocks = list(TICKET_FENCE.finditer(text))
    if len(blocks) != 1:
        raise ValueError(f'{path}: expected one plan-ticket block, found {len(blocks)}')
    ticket = json.loads(blocks[0].group(1))
    kept = []
    for line in text[blocks[0].end():].splitlines(keepends=True):
        if line.rstrip('\r\n') == ANSWER_KEY:
            break
        kept.append(line)
    ticket['file'] = str(path)
    ticket['body'] = ''.join(kept).strip('\n') + '\n'
    return ticket


def resolve_argv(argv, builds, out):
    """Replace the placeholders of a command by whole elements (conventions, "Commands in tickets")."""
    writer, reference, debug = builds['writer'], builds['reference'], builds['debug']
    whole = {'{PY}': ['python3', '-I'], '{NPY}': list(NPY), '{TESTS}': [f'{writer}/tests/phosphor_tests'],
             '{SYNTAX}': ['bash', 'tools/syntax_check_macos.sh', writer], '{ARGS}': [f'{writer}/tests/launch_args_check'],
             '{APP}': [f'{reference}/phosphor'], '{APP_DEBUG}': [f'{debug}/phosphor'], '{OUT}': [out], '{DEBUG_DIR}': [debug]}
    result = []
    for element in argv:
        if element in whole:
            result += whole[element]
        elif element.startswith('{OUT}/'):
            result.append(f'{out}/{element[len("{OUT}/"):]}')
        elif element.startswith('{DEBUG_DIR}/'):
            result.append(f'{debug}/{element[len("{DEBUG_DIR}/"):]}')
        elif '{' in element:
            raise Refused(f'unknown placeholder {element}')
        else:
            result.append(element)
    return result


def git_show(repo, base, path):
    result = subprocess.run(['git', '-C', str(repo), 'show', f'{base}:{path}'], capture_output=True)
    return result.stdout if result.returncode == 0 else None


def resolve_anchor(repo, base, anchor):
    """(1-based line of the first character of anchor["find"], excerpt: the line and two lines each side as "<n>: <text>")."""
    raw = git_show(repo, base, anchor['file'])
    count = 0 if raw is None else raw.decode('utf-8', errors='replace').count(anchor['find'])
    if raw is None or count != 1:
        raise Refused(f'anchor broken: {anchor["file"]}: {anchor["find"]} occurs {count} times at {base}')
    text = raw.decode('utf-8', errors='replace')
    line = text.count('\n', 0, text.index(anchor['find'])) + 1
    lines = text.splitlines()
    first, last = max(1, line - 2), min(len(lines), line + 2)
    return line, '\n'.join(f'{n}: {lines[n - 1][:EXCERPT_WIDTH]}' for n in range(first, last + 1))


def test_names(ticket, phase):
    """The ctest names a brief requires, in order and without duplicates (see the ticket, "Ticket fields")."""
    tid = ticket['id']
    ids = [t['id'] for t in ticket.get('tests', [])]
    names = []

    def add(name):
        if name not in names:
            names.append(name)
    if any(i.startswith(phase.upper() + ' ') for i in ids):
        add(f'{phase}_{tid}_doctest')
    stems = [m.group(1) for m in (re.fullmatch(r'tools/test_([^/]+)\.py', p) for p in ticket.get('owns', [])) if m]
    for position, stem in enumerate(stems):
        add(f'{phase}_{tid}_python' if position == 0 else f'{phase}_{tid}_python_{stem}')
    for i in ids:
        if i.startswith(f'{phase}_{tid}_') and re.fullmatch(r'[a-z0-9_]+', i):
            add(i)
    return names


def brief_block(ticket, base, builds, phase):
    """The `json f16-brief` object of a ticket at a base commit."""
    tid = ticket['id']
    tests = test_names(ticket, phase)
    cpu = [t for t in tests if not t.startswith(f'{phase}_{tid}_msl_')]
    red = {'kind': 'cpu', 'tests': cpu} if cpu else {'kind': 'gpu', 'reason': GPU_RED_REASON}
    quiet = 'quiet-window' in ticket.get('needs', [])
    gates = []
    for gate in ticket.get('gates', []):
        if 'argv' not in gate:
            print(f'gate {gate["id"]}: no argv (not runnable from the brief)', file=sys.stderr)
            continue
        if not gate.get('control_argv') or ('control_expect_exit' not in gate and 'control_expect_regex' not in gate):
            raise Refused(f'gate {gate["id"]}: argv without control_argv')
        out = f'build/{phase}-gates/{tid}/{gate["id"]}/out'
        weight = 2 if quiet and gate.get('level') in ('L2', 'L3') else 1

        def command(argv):
            resolved = resolve_argv(argv, builds, out)
            return LOCK_PREFIX + resolved if weight == 1 and argv[0] in APP_PLACEHOLDERS else resolved
        control = {'cmd': command(gate['control_argv']), 'expect': 'fail'}
        if 'control_expect_exit' in gate:
            control['expect_exit'] = gate['control_expect_exit']
        if 'control_expect_regex' in gate:
            control['expect_regex'] = gate['control_expect_regex']
        entry = {'id': gate['id'], 'cmd': command(gate['argv']), 'expect_exit': gate.get('expect_exit', 0), 'control': control,
                 'weight': weight}
        if 'expect_regex' in gate:
            entry['expect_regex'] = gate['expect_regex']
        if 'timeout' in gate:
            entry['timeout'] = gate['timeout']
        gates.append(entry)
    return {'ticket': tid, 'wave': 0, 'base': base, 'allow': list(ticket.get('owns', [])), 'red': red, 'tests': tests,
            'gates': gates}


def rev_parse(repo, rev):
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}'], capture_output=True, text=True)
    if result.returncode != 0:
        raise UsageProblem(f'unknown base {rev}')
    return result.stdout.strip()


def render(repo, phase, ticket_id, base, builds):
    """The text of the brief of one ticket; raises Refused (exit 1) or UsageProblem (exit 2)."""
    base = rev_parse(repo, base)
    matches = sorted((Path(repo) / '.scratch' / phase / 'tickets').glob(f'{ticket_id}-*.md'))
    if len(matches) != 1:
        raise UsageProblem(f'unknown ticket {ticket_id}')
    path = matches[0]
    try:
        ticket = load_ticket(path)
    except ValueError as error:
        raise UsageProblem(str(error)) from None
    if ticket.get('id') != ticket_id:
        raise UsageProblem(f'{path.name}: the ticket declares id {ticket.get("id")!r}, not {ticket_id}')
    rules_path = f'.scratch/{phase}/writer-rules.md'
    rules = git_show(repo, base, rules_path)
    if rules is None:
        raise Refused(f'rules file {rules_path} missing at {base}')
    body = ticket['body']
    if re.search(r'^```json f16-brief', body, re.M):
        raise Refused('the ticket text holds a json f16-brief fence')
    listed = {t['id'] for t in ticket.get('tests', [])}
    for name in sorted(set(re.findall(rf'\b{re.escape(phase)}_{re.escape(ticket_id)}_msl_[a-z0-9_]+\b', body))):
        if name not in listed:
            raise Refused(f'probe ctest {name} is not a test id')
    anchors = []
    for anchor in ticket.get('anchors', []):
        line, excerpt = resolve_anchor(repo, base, anchor)
        anchors.append(f'{anchor["file"]}:{line} — {anchor["why"]}\n```\n{excerpt}\n```\n')
    block = brief_block(ticket, base, builds, phase)
    shown = f'build/{phase}-gates/{ticket_id}/<gate id>/out'
    commands = [f'- {p} = ' + ' '.join(resolve_argv([p], builds, shown)) for p in PLACEHOLDER_ORDER]
    digest = lambda data: hashlib.sha256(data).hexdigest()
    parts = [f'# Brief {ticket_id} — {ticket["title"]}\n',
             f'Ticket: .scratch/{phase}/tickets/{path.name} sha256 {digest(path.read_bytes())} base {base}\n'
             f'Standing rules: {rules_path} sha256 {digest(rules)}\n',
             '## Anchors\n\n' + '\n'.join(anchors) if anchors else '## Anchors\n\nNone.\n',
             '## Commands\n\n' + '\n'.join(commands) + '\n',
             '## Ticket\n\n' + body,
             '## Machine block\n\n```json f16-brief\n' + json.dumps(block, indent=1) + '\n```\n']
    return '\n'.join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = parser.add_subparsers(dest='verb', required=True)
    r = sub.add_parser('render', allow_abbrev=False)
    r.add_argument('--phase', required=True)
    r.add_argument('--ticket', required=True)
    r.add_argument('--base', required=True)
    r.add_argument('--repo', default='.')
    r.add_argument('--writer-build', default='build/f16-writer')
    r.add_argument('--reference-build', default='build/f16-reference')
    r.add_argument('--debug-build', default='build/f17-debug')
    r.add_argument('--out')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[a-z][a-z0-9]*', args.phase):
        parser.error(f'phase {args.phase!r} is not a lower-case phase name')
    builds = {'writer': args.writer_build, 'reference': args.reference_build, 'debug': args.debug_build}
    try:
        text = render(args.repo, args.phase, args.ticket, args.base, builds)
    except Refused as error:
        print(str(error), file=sys.stderr)
        return 1
    except UsageProblem as error:
        print(str(error), file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path(args.repo) / '.scratch' / args.phase / 'briefs' / f'{args.ticket}.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(f'phase_brief: brief {args.ticket} written ({len(text)} bytes)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
