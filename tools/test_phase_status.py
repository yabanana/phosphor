#!/usr/bin/env python3
"""F17 00b: tests of tools/phase_status.py and of the phase parameter of tools/f16_gates.py (conventions rule R13)."""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import f16_gates  # noqa: E402
import phase_brief  # noqa: E402

STATUS = TOOLS / 'phase_status.py'
BUILDS = {'writer': 'build/f16-writer', 'reference': 'build/f16-reference', 'debug': 'build/f17-debug'}
PHASE = 'zz'
APP = ['{APP}', '--frames', '1']
RUNNER = ['{PY}', 'tools/f17_check.py', 'run', 'CHN-2', '--binary', '{APP}', '--out', '{OUT}', '--wait-lock']


def gate(gid, level, argv, **extra):
    return {'id': gid, 'level': level, 'argv': argv, 'expect_exit': 0, 'control_argv': argv + ['--fixture-control'],
            'control_expect_exit': 1, **extra}


def ticket(tid, needs, blocked, gates, kind='code'):
    return {'id': tid, 'title': 'fixture', 'epic': 'F17.0', 'kind': kind, 'roadmap': [],
            'blocked_by': [{'id': b, 'why': 'fixture'} for b in blocked], 'needs': needs, 'decisions': [], 'lane': 'foundation',
            'owns': [], 'anchors': [], 'tests': [], 'gates': gates, 'state': 'frozen'}


def fixture_tickets():
    return {'12': ticket('12', [], ['22'], [gate('BLM-9', 'L3', APP, threshold_value=0.5), gate('BLM-10', 'L3', APP)]),
            '13': ticket('13', ['quiet-window'], [], [gate('FUS-0', 'L3', APP, threshold_value=None)]),
            '22': ticket('22', [], [], [gate('DOF-1', 'L2', APP), gate('CHN-2', 'L3', RUNNER)])}


def git(repo, *args, check=True):
    proc = subprocess.run(['git', '-C', str(repo), '-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid',
                           '-c', 'commit.gpgsign=false', *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f'git {" ".join(args)}: {proc.stderr.strip()}')
    return proc.stdout.strip()


def write_tickets(repo, tickets):
    folder = Path(repo) / '.scratch' / PHASE / 'tickets'
    folder.mkdir(parents=True, exist_ok=True)
    for tid, obj in tickets.items():
        (folder / f'{tid}-fixture.md').write_text(f'# Fixture {tid}\n\n```json plan-ticket\n{json.dumps(obj, indent=1)}\n```\n\n## Objective\nx\n')


def make_repo(root, tickets=None):
    repo = Path(root) / 'repo'
    repo.mkdir()
    git(repo, 'init', '-q', '-b', f'phase/{PHASE}')
    write_tickets(repo, tickets if tickets is not None else fixture_tickets())
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'fixture tickets')
    return repo


def commit_brief(repo, tickets, tid):
    """Commit the fixture brief of ticket TID on the phase branch (the block format of tools/phase_brief.py)."""
    base = git(repo, 'rev-parse', 'HEAD')
    block = phase_brief.brief_block(tickets[tid], base, BUILDS, PHASE)
    path = Path(repo) / '.scratch' / PHASE / 'briefs' / f'{tid}.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'# Brief {tid}\n\n```json f16-brief\n{json.dumps(block, indent=1)}\n```\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', f'brief {tid}')
    return block


def merge_ticket(repo, tid, subject=None):
    """Make a side commit and merge it with --no-ff; returns the side commit (the second parent)."""
    git(repo, 'checkout', '-q', '-b', f'side-{tid}')
    (Path(repo) / f'work-{tid}.txt').write_text(f'work of {tid}\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', f'work {tid}')
    side = git(repo, 'rev-parse', 'HEAD')
    git(repo, 'checkout', '-q', f'phase/{PHASE}')
    git(repo, 'merge', '-q', '--no-ff', '-m', subject or f'{tid}: merge (written, not verified)', f'side-{tid}')
    return side


def run_tool(repo, *args):
    proc = subprocess.run([sys.executable, '-I', str(STATUS), args[0], '--phase', PHASE, '--repo', str(repo), *args[1:]],
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def record_ready(repo, tid, head, green=True):
    path = Path(repo).parent / f'ready-{tid}.json'
    path.write_text(json.dumps({'ticket': tid, 'head': head, 'green': green, 'items': [], 'seconds': 1}))
    code, _, err = run_tool(repo, 'record-ready', '--ticket', tid, '--from', str(path))
    assert code == 0, f'record-ready exit {code}: {err}'


def reach_merged(repo, tickets, tid, subject=None):
    commit_brief(repo, tickets, tid)
    side = merge_ticket(repo, tid, subject)
    record_ready(repo, tid, side)
    return side


def write_result(repo, tid, gid, status, head=None):
    path = Path(repo) / 'build' / f'{PHASE}-gates' / tid / gid / 'result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'ticket': tid, 'id': gid, 'status': status, 'head': head}))


def status_lines(repo):
    code, out, err = run_tool(repo, 'status')
    assert code == 0, f'status exit {code}: {err}'
    return out.splitlines()


def make_manifest(repo, name='manifest.json'):
    path = Path(repo).parent / name
    code, _, err = run_tool(repo, 'manifest', '--out', str(path))
    assert code == 0, f'manifest exit {code}: {err}'
    return path, json.loads(path.read_text())


def test_00b_state_needs_every_lower_evidence():
    with tempfile.TemporaryDirectory() as root:
        repo = make_repo(root)
        write_result(repo, '12', 'BLM-9', 'green')
        write_result(repo, '12', 'BLM-10', 'green')
        lines = status_lines(repo)
        assert '12 planned' in lines, lines
        assert '12 problem: gate results without a merge commit' in lines, lines


def test_00b_merge_subject_may_carry_a_description():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        reach_merged(repo, tickets, '12', '12: merge bloom kernels (written, not verified)')
        lines = status_lines(repo)
        assert '12 merged' in lines, lines
        assert not [l for l in lines if l.startswith('12 problem')], lines


def test_00b_ready_record_must_match_the_merged_head():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        commit_brief(repo, tickets, '12')
        other = git(repo, 'rev-parse', 'HEAD')
        merge_ticket(repo, '12')
        record_ready(repo, '12', other)
        lines = status_lines(repo)
        assert '12 written' in lines, lines
        assert '12 problem: ready record head differs from the merged head' in lines, lines


def test_00b_red_gate_blocks_verified():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        reach_merged(repo, tickets, '12')
        write_result(repo, '12', 'BLM-9', 'green')
        write_result(repo, '12', 'BLM-10', 'red')
        lines = status_lines(repo)
        assert '12 merged' in lines, lines
        write_result(repo, '12', 'BLM-10', 'green')
        assert '12 verified' in status_lines(repo)


def test_00b_two_rows_of_one_ticket_reach_verified():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        base = git(repo, 'rev-parse', 'HEAD')
        brief = phase_brief.brief_block(tickets['12'], base, BUILDS, PHASE)
        reach_merged(repo, tickets, '12')

        def fake(cmd):
            if Path(cmd[2]).name == 'f16_collect.py':
                return subprocess.CompletedProcess(cmd, 0, '', '')
            if Path(cmd[2]).name == 'f16_triage.py':
                Path(cmd[3], 'triage.json').write_text(json.dumps({'class': 'gate-miss', 'owner': 'writer'}))
                return subprocess.CompletedProcess(cmd, 0, '', '')
            record_dir = Path(cmd[cmd.index('--record') + 1])
            code = 0 if record_dir.name == 'gate' else 1
            expect = int(cmd[cmd.index('--expect-exit') + 1])
            (record_dir / 'log.txt').write_text('')
            (record_dir / 'record.json').write_text(json.dumps({'passed': code == expect, 'returncode': code}))
            return subprocess.CompletedProcess(cmd, 0 if code == expect else 1, '', '')
        out = repo / 'build' / 'zz-gates' / '12'
        for gid in ('BLM-9', 'BLM-10'):
            f16_gates.run_gates(brief, out, [gid], TOOLS, runner=fake, cwd=str(repo), phase=PHASE)
        only_last = json.loads((out / 'gates.json').read_text())
        assert [r['id'] for r in only_last['results']] == ['BLM-10'], only_last
        lines = status_lines(repo)
        assert '12 verified' in lines, lines


def test_00b_gpu_lock_wait_is_outside_the_time_limit():
    record = Path('rec')
    cmd = ['python3', '-I', 'tools/gpu_lock.py', 'build/f16-reference/phosphor', '--frames', '1']
    line = f16_gates.wrapped(cmd, 1, 'test', record, 0, 600, TOOLS, phase=PHASE)
    names = [Path(e).name for e in line]
    lock, checked = names.index('gpu_lock.py'), names.index('run_checked.py')
    assert lock < checked, names
    assert 'gpu_lock.py' not in names[checked:], names
    assert line[-3:] == ['build/f16-reference/phosphor', '--frames', '1'], line
    assert f16_gates.wrapped(cmd, 1, 'test', record, 0, 600, TOOLS, phase='f16') == f16_gates.wrapped(cmd, 1, 'test', record, 0, 600, TOOLS)
    runner = ['python3', '-I', 'tools/f17_check.py', 'run', 'CHN-2', '--wait-lock']
    line = f16_gates.wrapped(runner, 1, 'test', record, 0, 600, TOOLS, phase=PHASE)
    assert line[-len(runner):] == runner, line


def test_00b_manifest_has_one_row_per_gate_with_argv():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        tickets['12']['gates'] = [tickets['12']['gates'][0]]
        tickets['22']['gates'] = [tickets['22']['gates'][0]]
        del tickets['13']
        repo = make_repo(root, tickets)
        _, doc = make_manifest(repo)
        assert [r['gate'] for r in doc['rows']] == ['DOF-1', 'BLM-9'], doc['rows']
        row = doc['rows'][0]
        assert list(row) == ['row', 'ticket', 'gate', 'level', 'weight', 'needs', 'cmd', 'expect_exit', 'control', 'run'], list(row)
        assert row['run'] == ['python3', '-I', 'tools/f16_gates.py', '--phase', PHASE, '--ticket', '22', '--only', 'DOF-1'], row['run']
        assert row['cmd'] == ['python3', '-I', 'tools/gpu_lock.py', 'build/f16-reference/phosphor', '--frames', '1'], row['cmd']
        # Second part: a gate with argv and no control is a refusal (exit 1), not a usage error (exit 2).
        del tickets['22']['gates'][0]['control_argv']
        write_tickets(repo, tickets)
        target = Path(root) / 'refused.json'
        code, _, err = run_tool(repo, 'manifest', '--out', str(target))
        assert code == 1, (code, err)
        assert not target.exists()
        assert 'refused: 22:' in err, err


def test_00b_gate_without_argv_is_uncovered():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        for key in ('argv', 'control_argv', 'control_expect_exit'):
            del tickets['12']['gates'][0][key]
        repo = make_repo(root, tickets)
        path, doc = make_manifest(repo)
        assert {'ticket': '12', 'gate': 'BLM-9', 'reason': 'no argv'} in doc['uncovered'], doc['uncovered']
        assert 'BLM-9' not in [r['gate'] for r in doc['rows']]
        code, out, _ = run_tool(repo, 'check-manifest', str(path))
        assert code == 1, code
        assert 'uncovered: BLM-9 (ticket 12): no argv' in out.splitlines(), out


def test_00b_removed_row_is_reported():
    with tempfile.TemporaryDirectory() as root:
        repo = make_repo(root)
        path, doc = make_manifest(repo)
        code, out, _ = run_tool(repo, 'check-manifest', str(path))
        assert code == 0 and out == '', (code, out)
        doc['rows'] = [r for r in doc['rows'] if r['gate'] != 'DOF-1']
        path.write_text(json.dumps(doc))
        code, out, _ = run_tool(repo, 'check-manifest', str(path))
        assert code == 1, code
        assert 'uncovered: DOF-1 (ticket 22): no row' in out.splitlines(), out


def test_00b_brief_that_differs_from_its_row_is_reported():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        commit_brief(repo, tickets, '12')
        path, _ = make_manifest(repo)
        code, out, _ = run_tool(repo, 'check-manifest', str(path))
        assert code == 0, (code, out)
        changed = copy.deepcopy(tickets)
        changed['12']['gates'][0]['argv'] = ['{APP}', '--frames', '2']
        write_tickets(repo, changed)
        path, _ = make_manifest(repo, 'manifest2.json')
        code, out, _ = run_tool(repo, 'check-manifest', str(path))
        assert code == 1, (code, out)
        assert 'stale brief: BLM-9' in out.splitlines(), out
        assert 'stale row: BLM-9' not in out.splitlines(), out


def test_00b_argv_json_holds_application_commands_only():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        tickets = {'22': tickets['22']}
        repo = make_repo(root, tickets)
        path, _ = make_manifest(repo)
        target = Path(root) / 'argv.json'
        code, out, _ = run_tool(repo, 'check-manifest', str(path), '--argv-json', str(target))
        assert code == 0, (code, out)
        entries = json.loads(target.read_text())['entries']
        expected = [{'id': 'DOF-1', 'argv': ['--frames', '1']}, {'id': 'DOF-1#control', 'argv': ['--frames', '1', '--fixture-control']}]
        assert entries == expected, entries


def test_00b_timing_rows_come_last():
    with tempfile.TemporaryDirectory() as root:
        repo = make_repo(root)
        _, doc = make_manifest(repo)
        assert [r['gate'] for r in doc['rows']] == ['DOF-1', 'CHN-2', 'BLM-9', 'BLM-10', 'FUS-0'], doc['rows']
        assert [r['row'] for r in doc['rows']] == [0, 1, 2, 3, 4]
        fus = doc['rows'][-1]
        assert fus['weight'] == 2 and fus['needs'] == ['quiet-window'], fus


def test_00b_pending_states():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        (repo / 'flags').mkdir()
        (repo / 'flags' / 'fired.txt').write_text('fired\n')
        (repo / 'flags' / 'answer.txt').write_text('answer yes\n')

        def entry(eid, trigger, resolved):
            return {'id': eid, 'trigger': trigger, 'resolved': resolved, 'what': 'fixture'}
        folder = repo / '.scratch' / PHASE / 'pending'
        folder.mkdir(parents=True)
        pending = [entry('A', {'file': 'flags/fired.txt', 'regex': '^fired$'}, {'file': 'flags/answer.txt', 'regex': '^answer no$'}),
                   entry('B', {'file': 'flags/absent.txt', 'regex': '.'}, {'file': 'flags/answer.txt', 'regex': '.'}),
                   entry('C', {'file': 'flags/fired.txt', 'regex': '^fired$'}, {'file': 'flags/answer.txt', 'regex': '^answer yes$'}),
                   entry('D', {'merged': '12'}, {'file': 'flags/answer.txt', 'regex': '.'})]
        (folder / '22.json').write_text(json.dumps({'schema': 'phos.phase-pending.v1', 'pending': pending}))
        code, out, _ = run_tool(repo, 'pending')
        assert code == 1, code
        assert out.splitlines() == ['due A owner 22', 'waiting B owner 22', 'done C owner 22', 'waiting D owner 22'], out
        code, _, _ = run_tool(repo, 'complete')
        assert code == 1, code
        # With every ticket merged and only fired, resolved entries the registry is complete; one due entry breaks it again.
        for tid in ('12', '13', '22'):
            reach_merged(repo, tickets, tid)
        (folder / '22.json').write_text(json.dumps({'schema': 'phos.phase-pending.v1', 'pending': [pending[2], pending[3]]}))
        code, out, _ = run_tool(repo, 'pending')
        assert code == 0 and out.splitlines() == ['done C owner 22', 'done D owner 22'], (code, out)
        code, _, _ = run_tool(repo, 'complete')
        assert code == 0, code
        (folder / '22.json').write_text(json.dumps({'schema': 'phos.phase-pending.v1', 'pending': [pending[0], pending[3]]}))
        code, _, _ = run_tool(repo, 'complete')
        assert code == 1, code


def test_00b_threshold_file_follows_the_gate_objects():
    with tempfile.TemporaryDirectory() as root:
        tickets = fixture_tickets()
        repo = make_repo(root, tickets)
        path = Path(root) / 'thresholds.json'
        code, _, err = run_tool(repo, 'thresholds', '--out', str(path))
        assert code == 0, err
        doc = json.loads(path.read_text())
        assert doc['gates']['BLM-9'] == {'ticket': '12', 'threshold': None, 'value': 0.5}, doc
        assert list(doc['gates']) == sorted(doc['gates'])
        code, out, _ = run_tool(repo, 'check-thresholds', str(path))
        assert code == 0 and out == '', (code, out)
        tickets['12']['gates'][0]['threshold_value'] = 0.25
        write_tickets(repo, tickets)
        code, out, _ = run_tool(repo, 'check-thresholds', str(path))
        assert code == 1, code
        assert 'stale threshold: BLM-9' in out.splitlines(), out
        doc = json.loads(path.read_text())
        del doc['gates']['DOF-1']
        doc['gates']['GHOST-1'] = {'ticket': '99', 'threshold': None, 'value': None}
        path.write_text(json.dumps(doc))
        code, out, _ = run_tool(repo, 'check-thresholds', str(path))
        assert 'missing threshold: DOF-1' in out.splitlines() and 'unknown gate: GHOST-1' in out.splitlines(), out


def test_00b_gate_without_a_number_gives_null_and_passes():
    with tempfile.TemporaryDirectory() as root:
        repo = make_repo(root)
        path = Path(root) / 'thresholds.json'
        code, _, err = run_tool(repo, 'thresholds', '--out', str(path))
        assert code == 0, err
        gates = json.loads(path.read_text()).get('gates', {})
        assert 'FUS-0' in gates, 'no key FUS-0 in gates'
        assert gates['FUS-0']['value'] is None, gates['FUS-0']
        code, out, _ = run_tool(repo, 'check-thresholds', str(path))
        assert code == 0, (code, out)


def main():
    failures = 0
    for name, function in list(globals().items()):
        if name.startswith('test_00b_') and callable(function):
            try:
                function()
            except TypeError as error:
                failures += 1
                text = str(error)
                print(f'FAIL {name}: ' + ('no phase parameter' if 'phase' in text else f'TypeError: {text}'))
            except Exception as error:  # noqa: BLE001 - rule R13: an exception is a failing test
                failures += 1
                print(f'FAIL {name}: {type(error).__name__}: {error}')
    print('OK' if failures == 0 else f'FAILED {failures}')
    return 0 if failures == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
