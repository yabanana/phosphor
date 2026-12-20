#!/usr/bin/env python3
"""F17 00b: implementation state, device manifest, threshold file and pending registry of a phase.

  python3 -I tools/phase_status.py status --phase f17 [--repo DIR] [--json]
  python3 -I tools/phase_status.py record-ready --phase f17 --ticket ID --from FILE
  python3 -I tools/phase_status.py manifest --phase f17 --out FILE
  python3 -I tools/phase_status.py check-manifest --phase f17 FILE [--argv-json OUT]
  python3 -I tools/phase_status.py pending --phase f17
  python3 -I tools/phase_status.py complete --phase f17
  python3 -I tools/phase_status.py thresholds --phase f17 --out FILE
  python3 -I tools/phase_status.py check-thresholds --phase f17 FILE

The state of a ticket is computed from evidence only (git history, ticket files, result files); every state needs the
evidence of the states before it. The tool starts no build and no GPU process and takes no lock.
Exit 0 ok, 1 a problem was found (or a refusal of the brief generator), 2 usage error or unreadable input.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_brief  # noqa: E402
import phase_brief  # noqa: E402

BUILDS = {'writer': 'build/f16-writer', 'reference': 'build/f16-reference', 'debug': 'build/f17-debug'}
UNLISTED_KINDS = ('planning', 'decision', 'spike')
STATES = ('planned', 'launched', 'written', 'merged', 'smoked', 'verified')
MANIFEST_SCHEMA = 'phos.phase-manifest.v1'
THRESHOLD_SCHEMA = 'phos.phase-thresholds.v1'
PENDING_SCHEMA = 'phos.phase-pending.v1'
SHA = re.compile(r'^[0-9a-f]{40}$')


class Unreadable(Exception):
    """An input file that cannot be used (exit 2)."""


class CycleError(Exception):
    """The blocked_by relation of the tickets has a cycle (exit 2)."""


def rank(state):
    return STATES.index(state)


def run_git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True)


def load_tickets(repo, phase):
    """Every ticket of .scratch/<phase>/tickets/ in id order (Python string order); OSError/ValueError propagate (exit 2)."""
    folder = Path(repo) / '.scratch' / phase / 'tickets'
    tickets = [phase_brief.load_ticket(path) for path in sorted(folder.glob('*.md'))]
    return sorted(tickets, key=lambda t: t['id'])


def read_object(path, what):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise Unreadable(f'unreadable {what}: {path}: {error}') from None
    if not isinstance(data, dict):
        raise Unreadable(f'unreadable {what}: {path}: not a JSON object')
    return data


def read_optional_object(path):
    """The JSON object of a file, or None when it is absent, unparsable or not an object."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------------------------------------------- states

def merge_commits(repo, phase):
    """[(commit, [parents], subject)] of the first-parent merges of the phase branch, newest first."""
    proc = run_git(repo, 'log', '--first-parent', '--merges', '--format=%H%x09%P%x09%s', f'phase/{phase}')
    merges = []
    for line in proc.stdout.splitlines() if proc.returncode == 0 else []:
        commit, parents, subject = (line.split('\t', 2) + ['', ''])[:3]
        merges.append((commit, parents.split(), subject))
    return merges


def matching_merges(merges, tid):
    pattern = re.compile(rf'^{re.escape(tid)}: merge( .*)? \(written, not verified\)$')
    return [m for m in merges if pattern.match(m[2])]


def is_ancestor(repo, older, newer):
    return run_git(repo, 'merge-base', '--is-ancestor', older, newer).returncode == 0


def smoke_state(repo, phase, tid, newest):
    """(holds, problem): the smoke record of a ticket against its newest merge commit."""
    path = Path(repo) / 'build' / f'{phase}-smoke' / tid / 'smoke.json'
    if not path.exists():
        return False, None
    record = read_optional_object(path)
    if record is None or not isinstance(record.get('passed'), bool) or not isinstance(record.get('commit'), str) \
            or not SHA.match(record['commit']):
        return False, 'unreadable smoke record'
    if not record['passed'] or newest is None:
        return False, None
    commit = record['commit']
    holds = is_ancestor(repo, newest, commit) and is_ancestor(repo, commit, f'phase/{phase}')
    return holds, None


def ticket_status(repo, phase, ticket, merges):
    """(state, problems, heads) of one ticket."""
    tid = ticket['id']
    repo = Path(repo)
    gates = ticket.get('gates', [])
    launched = run_git(repo, 'show', f'phase/{phase}:.scratch/{phase}/briefs/{tid}.md').returncode == 0
    ready = read_optional_object(repo / 'build' / f'{phase}-status' / 'ready' / f'{tid}.json')
    written = launched and ready is not None and ready.get('green') is True
    matching = matching_merges(merges, tid)
    seconds = {m[1][1] for m in matching if len(m[1]) > 1}
    merged = written and bool(matching) and ready.get('head') in seconds
    results = {}
    for gate in gates:
        result = read_optional_object(repo / 'build' / f'{phase}-gates' / tid / gate['id'] / 'result.json')
        if result is not None:
            results[gate['id']] = result
    needs_smoke = any(g.get('level') == 'L2' for g in gates)
    smoked, smoke_problem = (False, None)
    if needs_smoke:
        smoked, smoke_problem = smoke_state(repo, phase, tid, matching[0][0] if matching else None)
    reached = 'planned'
    if launched:
        reached = 'launched'
        if written:
            reached = 'written'
            if merged:
                reached = 'merged'
                if smoked or not needs_smoke:
                    if smoked:
                        reached = 'smoked'
                    if all(results.get(g['id'], {}).get('status') == 'green' for g in gates):
                        reached = 'verified'
    problems = []
    if ready is not None and not launched:
        problems.append('ready record without a brief')
    if matching and ready is None:
        problems.append('merge commit without a ready record')
    if ready is not None and matching and ready.get('head') not in seconds:
        problems.append('ready record head differs from the merged head')
    if results and rank(reached) < rank('merged'):
        problems.append('gate results without a merge commit')
    if smoke_problem:
        problems.append(smoke_problem)
    heads = {gid: result.get('head') for gid, result in results.items()}
    return reached, problems, heads


def listed(tickets):
    return [t for t in tickets if t.get('kind') not in UNLISTED_KINDS]


def all_states(repo, phase, tickets):
    merges = merge_commits(repo, phase)
    return {t['id']: ticket_status(repo, phase, t, merges) for t in listed(tickets)}


def cmd_status(args):
    tickets = load_tickets(args.repo, args.phase)
    states = all_states(args.repo, args.phase, tickets)
    if args.json:
        print(json.dumps([{'ticket': tid, 'state': state, 'problems': problems, 'heads': heads}
                          for tid, (state, problems, heads) in states.items()], indent=1))
        return 0
    for tid, (state, problems, _) in states.items():
        print(f'{tid} {state}')
        for problem in problems:
            print(f'{tid} problem: {problem}')
    return 0


def cmd_record_ready(args):
    record = read_object(args.source, 'ready record')
    if record.get('ticket') != args.ticket:
        print(f'ready record is for ticket {record.get("ticket")}, not {args.ticket}', file=sys.stderr)
        return 1
    target = Path(args.repo) / 'build' / f'{args.phase}-status' / 'ready' / f'{args.ticket}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(Path(args.source).read_text(encoding='utf-8'), encoding='utf-8')
    return 0


# --------------------------------------------------------------------------------------------------------- pending registry

def pattern_matches(repo, spec):
    """True when the file of SPEC exists and its regex matches with re.M (the F16 `file` trigger form)."""
    target = Path(repo) / spec['file']
    return target.is_file() and re.search(spec['regex'], target.read_text(errors='replace'), re.M) is not None


def pending_entries(repo, phase, states):
    """[(owner ticket, entry id, state)] of every pending file, files in name order, entries in file order."""
    folder = Path(repo) / '.scratch' / phase / 'pending'
    entries = []
    for path in sorted(folder.glob('*.json')) if folder.is_dir() else []:
        doc = read_object(path, 'pending registry')
        for entry in doc.get('pending', []):
            trigger = entry['trigger']
            if 'merged' in trigger:
                fired = trigger['merged'] in states and rank(states[trigger['merged']][0]) >= rank('merged')
            else:
                fired = pattern_matches(repo, trigger)
            if not fired:
                state = 'waiting'
            else:
                state = 'done' if pattern_matches(repo, entry['resolved']) else 'due'
            entries.append((path.stem, entry['id'], state))
    return entries


# ------------------------------------------------------------------------------------------------------------------ manifest

def depths(tickets):
    """Dependency depth of every ticket: 0 without a blocker that has a ticket file, else 1 + the largest depth of those."""
    by_id = {t['id']: t for t in tickets}
    memo = {}

    def depth(tid, stack):
        if tid in memo:
            return memo[tid]
        if tid in stack:
            raise CycleError(f'dependency cycle through {tid}')
        blockers = [b['id'] for b in by_id[tid].get('blocked_by', []) if b['id'] in by_id]
        memo[tid] = 1 + max(depth(b, stack + [tid]) for b in blockers) if blockers else 0
        return memo[tid]
    return {tid: depth(tid, []) for tid in sorted(by_id)}


def compute_manifest(phase, tickets, skip_refused=False):
    """(document, refused ticket ids). A refusal raises Refused('<id>: <message>') unless SKIP_REFUSED collects it."""
    depth = depths(tickets)
    refused = {}
    items = []
    uncovered = []
    for ticket in tickets:
        tid = ticket['id']
        try:
            block = phase_brief.brief_block(ticket, '0' * 40, BUILDS, phase)
        except phase_brief.Refused as error:
            if not skip_refused:
                raise phase_brief.Refused(f'{tid}: {error}') from None
            refused[tid] = str(error)
            continue
        entries = {g['id']: g for g in block['gates']}
        quiet = 'quiet-window' in ticket.get('needs', [])
        needs = [n for n in ticket.get('needs', []) if n in ('gpu-window', 'quiet-window')]
        for position, gate in enumerate(ticket.get('gates', [])):
            key = (1 if quiet else 0, depth[tid], tid, position)
            if gate['id'] in entries:
                items.append((key, ticket, gate, entries[gate['id']], needs))
            elif gate.get('level') in ('L2', 'L3'):
                uncovered.append((key, {'ticket': tid, 'gate': gate['id'], 'reason': 'no argv'}))
    items.sort(key=lambda item: item[0])
    rows = []
    for n, (_, ticket, gate, entry, needs) in enumerate(items):
        row = {'row': n, 'ticket': ticket['id'], 'gate': gate['id'], 'level': gate.get('level'), 'weight': entry['weight'],
               'needs': needs, 'cmd': entry['cmd'], 'expect_exit': entry['expect_exit']}
        if 'expect_regex' in entry:
            row['expect_regex'] = entry['expect_regex']
        row['control'] = entry['control']
        if 'timeout' in entry:
            row['timeout'] = entry['timeout']
        row['run'] = ['python3', '-I', 'tools/f16_gates.py', '--phase', phase, '--ticket', ticket['id'], '--only', gate['id']]
        rows.append(row)
    uncovered.sort(key=lambda item: item[0])
    document = {'schema': MANIFEST_SCHEMA, 'phase': phase, 'rows': rows, 'uncovered': [u[1] for u in uncovered]}
    return document, refused


def dump(document):
    return json.dumps(document, indent=1) + '\n'


def cmd_manifest(args):
    tickets = load_tickets(args.repo, args.phase)
    document, _ = compute_manifest(args.phase, tickets)
    Path(args.out).write_text(dump(document), encoding='utf-8')
    return 0


ROW_KEYS = ('ticket', 'level', 'weight', 'needs', 'cmd', 'expect_exit', 'expect_regex', 'control', 'timeout', 'run')
BRIEF_KEYS = ('cmd', 'expect_exit', 'expect_regex', 'control', 'weight', 'timeout')
ABSENT = object()


def application_argv(cmd):
    """The elements after the application binary of CMD (after the optional gpu_lock prefix), or None for any other command."""
    rest = cmd[len(phase_brief.LOCK_PREFIX):] if cmd[:len(phase_brief.LOCK_PREFIX)] == phase_brief.LOCK_PREFIX else cmd
    if rest and rest[0] in (f'{BUILDS["reference"]}/phosphor', f'{BUILDS["debug"]}/phosphor'):
        return rest[1:]
    return None


def argv_entries(rows):
    entries = []
    for row in rows:
        for name, cmd in ((row['gate'], row['cmd']), (row['gate'] + '#control', row['control']['cmd'])):
            argv = application_argv(cmd)
            if argv is not None:
                entries.append({'id': name, 'argv': argv})
    return entries


def cmd_check_manifest(args):
    tickets = load_tickets(args.repo, args.phase)
    document = read_object(args.file, 'manifest')
    fresh, refused = compute_manifest(args.phase, tickets, skip_refused=True)
    if args.argv_json:
        Path(args.argv_json).write_text(json.dumps({'entries': argv_entries(fresh['rows'])}, indent=1) + '\n', encoding='utf-8')
    file_rows = [r for r in document.get('rows', []) if isinstance(r, dict)]
    by_gate = {r.get('gate'): r for r in file_rows}
    fresh_by_gate = {r['gate']: r for r in fresh['rows']}
    lines = []
    for item in fresh['uncovered']:
        lines.append(f'uncovered: {item["gate"]} (ticket {item["ticket"]}): no argv')
    for row in fresh['rows']:
        if row['gate'] not in by_gate:
            lines.append(f'uncovered: {row["gate"]} (ticket {row["ticket"]}): no row')
    for row in file_rows:
        if row.get('ticket') in refused:
            continue
        expected = fresh_by_gate.get(row.get('gate'))
        if expected is None or any(row.get(k, ABSENT) != expected.get(k, ABSENT) for k in ROW_KEYS):
            lines.append(f'stale row: {row.get("gate")}')
    briefs = {}
    for row in file_rows:
        tid = row.get('ticket')
        if tid in refused:
            continue
        if tid not in briefs:
            try:
                briefs[tid] = f16_brief.read_from_phase(tid, args.repo, f'phase/{args.phase}', args.phase)
            except f16_brief.BriefError as error:
                briefs[tid] = None if str(error).startswith('cannot read') else {'gates': []}
        if briefs[tid] is None:
            continue
        entry = next((g for g in briefs[tid]['gates'] if g['id'] == row.get('gate')), None)
        if entry is None or any(entry.get(k, ABSENT) != row.get(k, ABSENT) for k in BRIEF_KEYS):
            lines.append(f'stale brief: {row.get("gate")}')
    states = all_states(args.repo, args.phase, tickets)
    for _, entry_id, state in pending_entries(args.repo, args.phase, states):
        if state != 'done':
            lines.append(f'pending: {entry_id} is {state}')
    for tid in sorted(refused):
        lines.append(f'refused: {tid}: {refused[tid]}')
    for line in lines:
        print(line)
    return 1 if lines else 0


# ------------------------------------------------------------------------------------------------------------------ thresholds

def threshold_document(phase, tickets):
    gates = {}
    for ticket in tickets:
        for gate in ticket.get('gates', []):
            gates[gate['id']] = {'ticket': ticket['id'], 'threshold': gate.get('threshold'), 'value': gate.get('threshold_value')}
    return {'schema': THRESHOLD_SCHEMA, 'phase': phase, 'gates': {gid: gates[gid] for gid in sorted(gates)}}


def cmd_thresholds(args):
    document = threshold_document(args.phase, load_tickets(args.repo, args.phase))
    Path(args.out).write_text(dump(document), encoding='utf-8')
    return 0


def cmd_check_thresholds(args):
    fresh = threshold_document(args.phase, load_tickets(args.repo, args.phase))['gates']
    recorded = read_object(args.file, 'thresholds').get('gates', {})
    lines = []
    for gid, entry in fresh.items():
        if gid not in recorded:
            lines.append(f'missing threshold: {gid}')
        elif recorded[gid] != entry:
            lines.append(f'stale threshold: {gid}')
    for gid in sorted(set(recorded) - set(fresh)):
        lines.append(f'unknown gate: {gid}')
    for line in lines:
        print(line)
    return 1 if lines else 0


def cmd_pending(args):
    tickets = load_tickets(args.repo, args.phase)
    entries = pending_entries(args.repo, args.phase, all_states(args.repo, args.phase, tickets))
    for owner, entry_id, state in entries:
        print(f'{state} {entry_id} owner {owner}')
    return 1 if any(state == 'due' for _, _, state in entries) else 0


def cmd_complete(args):
    tickets = load_tickets(args.repo, args.phase)
    states = all_states(args.repo, args.phase, tickets)
    open_items = []
    for tid, (state, _, _) in states.items():
        if rank(state) < rank('merged'):
            open_items.append(f'{tid} {state}')
    for owner, entry_id, state in pending_entries(args.repo, args.phase, states):
        if state != 'done':
            open_items.append(f'pending {entry_id} is {state} (owner {owner})')
    for item in open_items:
        print(item)
    return 1 if open_items else 0


COMMANDS = {'status': cmd_status, 'record-ready': cmd_record_ready, 'manifest': cmd_manifest,
            'check-manifest': cmd_check_manifest, 'pending': cmd_pending, 'complete': cmd_complete, 'thresholds': cmd_thresholds, 'check-thresholds': cmd_check_thresholds}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)

    def add(name, *flags):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument('--phase', default='f17')
        p.add_argument('--repo', default='.')
        for flag in flags:
            p.add_argument(flag[0], **flag[1])
        return p
    add('status', ('--json', {'action': 'store_true'}))
    add('record-ready', ('--ticket', {'required': True}), ('--from', {'dest': 'source', 'required': True}))
    add('manifest', ('--out', {'required': True}))
    add('check-manifest', ('file', {}), ('--argv-json', {}))
    add('pending')
    add('complete')
    add('thresholds', ('--out', {'required': True}))
    add('check-thresholds', ('file', {}))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not re.fullmatch(r'[a-z][a-z0-9]*', args.phase):
        print(f'phase {args.phase!r} is not a lower-case phase name', file=sys.stderr)
        return 2
    handler = COMMANDS.get(args.command)
    if handler is None:
        return 0
    try:
        return handler(args)
    except phase_brief.Refused as error:
        print(f'refused: {error}', file=sys.stderr)
        return 1
    except Unreadable as error:
        print(str(error), file=sys.stderr)
        return 2
    except CycleError as error:
        print(str(error), file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
