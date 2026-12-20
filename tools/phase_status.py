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


COMMANDS = {'status': cmd_status, 'record-ready': cmd_record_ready}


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
