#!/usr/bin/env python3
"""F16-B0: run the gates of a ticket brief with their negative controls (b0-spec §5.1, writer-protocol §7).

For every gate of the brief's `gates` block (read from phase/f16, never from a writer slot):
  1. the gate command runs under the heavy lock (weight 1 for CPU gates, 2 for GPU gates) through
     `tools/run_checked.py --record`, and must end with `expect_exit` and match `expect_regex` (if given);
  2. its negative control runs the same way and must FAIL (non-zero exit or, when `expect_regex` is given for the
     control, a matching failure line) — a control that passes makes the gate `non-discriminating`, never green;
  3. every failing run is triaged (`tools/f16_triage.py`) so the verdict names a class, an owner and the evidence.
Results go to `<out>/<gate id>/{gate,control}/` and a summary `<out>/gates.json`. Opus runs this; writers never do
(their builds cannot start a GPU process anyway).

  python3 -I tools/f16_gates.py --ticket ID [--only GATE ...] [--out DIR] [--repo DIR] [--dry-run]
  python3 -I tools/f16_gates.py --self-test
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_brief  # noqa: E402


GPU_LOCK_PREFIX = ['python3', '-I', 'tools/gpu_lock.py']


def wrapped(cmd, weight, holder, record_dir, expect_exit, timeout, tools, phase='f16'):
    """The command line that runs CMD under the heavy lock and the run recorder.

    For a phase other than f16 a GPU command of weight 1 (the `tools/gpu_lock.py` prefix of ticket 00a, or a runner with
    `--wait-lock`) takes the shared GPU lock BEFORE run_checked starts its clock, so a lock wait is not charged to the gate's
    time limit; the command then runs without its prefix and the lock code inside it takes the private file at once."""
    heavy = [sys.executable, '-I', str(tools / 'heavy_lock.py'), 'run', '--weight', str(weight), '--holder', holder, '--']
    checked = [sys.executable, '-I', str(tools / 'run_checked.py'), '--record', str(record_dir), '--log', str(record_dir / 'log.txt'),
               '--expect-exit', str(expect_exit), '--timeout', str(timeout), '--no-exit-marker', '--']
    prefixed = list(cmd[:3]) == GPU_LOCK_PREFIX
    if phase != 'f16' and weight == 1 and (prefixed or '--wait-lock' in cmd):
        lock = [sys.executable, '-I', str(tools / 'gpu_lock.py'), 'env', f'F16_GPU_LOCK_FILE={record_dir}/gpu.lock']
        return heavy + lock + checked + (list(cmd[3:]) if prefixed else list(cmd))
    return heavy + checked + list(cmd)


def run_one(cmd, weight, holder, record_dir, expect_exit, timeout, tools, runner, phase='f16'):
    record_dir.mkdir(parents=True, exist_ok=True)
    proc = runner(wrapped(cmd, weight, holder, record_dir, expect_exit, timeout, tools, phase=phase))
    log = (record_dir / 'log.txt').read_text(errors='replace') if (record_dir / 'log.txt').exists() else ''
    record = {}
    if (record_dir / 'record.json').exists():
        record = json.loads((record_dir / 'record.json').read_text())
    return proc.returncode, log, record


def triage(record_dir, tools, runner, gate_result=None):
    """Collect the evidence of a red run (gate.json plus every collector), then classify it."""
    collect = [sys.executable, '-I', str(tools / 'f16_collect.py'), str(record_dir)]
    if gate_result is not None:
        (record_dir / 'gate-input.json').write_text(json.dumps(gate_result, indent=2) + '\n')
        collect += ['--gate', str(record_dir / 'gate-input.json')]
    runner(collect)
    proc = runner([sys.executable, '-I', str(tools / 'f16_triage.py'), str(record_dir)])
    path = record_dir / 'triage.json'
    return json.loads(path.read_text()) if path.exists() else {'class': 'unclassified', 'note': proc.stdout[-500:]}


def evaluate(gate, out, tools, runner, phase='f16'):
    gid = gate['id']
    weight = gate.get('weight', 2)
    timeout = gate.get('timeout', 600)
    result = {'id': gid}
    if phase != 'f16':
        (out / gid / 'out').mkdir(parents=True, exist_ok=True)  # the {OUT} folder of a manifest row (ticket 00a)
    code, log, record = run_one(gate['cmd'], weight, f'gate:{gid}', out / gid / 'gate', gate['expect_exit'], timeout, tools, runner,
                                phase=phase)
    regex_ok = 'expect_regex' not in gate or re.search(gate['expect_regex'], log, re.M) is not None
    gate_ok = record.get('passed', code == 0) and regex_ok
    control = gate['control']
    ccode, clog, crecord = run_one(control['cmd'], weight, f'control:{gid}', out / gid / 'control', 0, timeout, tools, runner,
                                   phase=phase)
    # A control must fail for its stated reason: its expected exit code and/or a matching line (f16_brief requires one),
    # so a crash or a missing binary never counts as a discriminating control (review B0).
    control_failed = ccode != 0 or not crecord.get('passed', True)
    if 'expect_exit' in control:
        control_failed = crecord.get('returncode', ccode) == control['expect_exit']
    if 'expect_regex' in control:
        control_failed = control_failed and re.search(control['expect_regex'], clog, re.M) is not None
    if not control_failed:
        result.update(status='non-discriminating', triage={'class': 'non-discriminating', 'owner': 'opus',
                                                           'evidence': [str(out / gid / 'control')]})
    elif gate_ok:
        result.update(status='green')
    else:
        gate_result = {'name': gid, 'passed': False, 'expected_exit': gate['expect_exit'], 'returncode': record.get('returncode', code),
                       'expect_regex': gate.get('expect_regex'), 'regex_matched': regex_ok}
        result.update(status='red', regex_matched=regex_ok, triage=triage(out / gid / 'gate', tools, runner, gate_result))
    return result


def run_gates(brief, out, only, tools, runner=None, cwd=None, phase='f16'):
    # Gate commands are relative to the ticket's worktree (--repo), never to wherever this script is started from
    # (review B0: from the phase worktree a relative build/... binary silently meant the base build).
    runner = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, cwd=cwd))
    out = Path(out).resolve()
    gates = [g for g in brief['gates'] if not only or g['id'] in only]
    missing = sorted(set(only or ()) - {g['id'] for g in gates})
    if missing:
        raise SystemExit(f'f16_gates: unknown gate ids {missing}')
    head = None
    if phase != 'f16':
        proc = subprocess.run(['git', '-C', cwd or '.', 'rev-parse', 'HEAD'], capture_output=True, text=True)
        head = proc.stdout.strip() if proc.returncode == 0 else None
    results = []
    for g in gates:
        results.append(evaluate(g, out, tools, runner, phase=phase))
        if phase != 'f16':
            # One result per gate: gates.json holds the gates of this call only, so the phase status reads these files.
            (out / g['id'] / 'result.json').write_text(json.dumps(
                {'ticket': brief['ticket'], 'id': g['id'], 'status': results[-1]['status'], 'head': head}, indent=2) + '\n')
    summary = {'ticket': brief['ticket'], 'results': results, 'green': all(r['status'] == 'green' for r in results)}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'gates.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def self_test():
    """Exercise the decision logic with a fake runner (no lock, no GPU, no subprocess)."""
    def fake_runner(outcomes):
        def run(cmd):
            if Path(cmd[2]).name == 'f16_collect.py':
                return subprocess.CompletedProcess(cmd, 0, '', '')
            if Path(cmd[2]).name == 'f16_triage.py':
                Path(cmd[3], 'triage.json').write_text(json.dumps({'class': 'gate-miss', 'owner': 'writer'}))
                return subprocess.CompletedProcess(cmd, 0, '', '')
            record_dir = Path(cmd[cmd.index('--record') + 1])
            inner = cmd[cmd.index('--no-exit-marker') + 2:]
            code, text = outcomes[inner[0]]
            expect = int(cmd[cmd.index('--expect-exit') + 1])
            (record_dir / 'log.txt').write_text(text)
            (record_dir / 'record.json').write_text(json.dumps({'passed': code == expect, 'returncode': code}))
            return subprocess.CompletedProcess(cmd, 0 if code == expect else 1, '', '')
        return run
    gate = {'id': 'G-1', 'cmd': ['good'], 'expect_exit': 0, 'expect_regex': r'^PASS$', 'weight': 1,
            'control': {'cmd': ['broken'], 'expect': 'fail', 'expect_regex': r'^FAIL$'}}
    brief = {'ticket': '06', 'gates': [gate]}
    cases = [
        ({'good': (0, 'PASS\n'), 'broken': (1, 'FAIL\n')}, 'green'),
        ({'good': (1, 'FAIL\n'), 'broken': (1, 'FAIL\n')}, 'red'),
        ({'good': (0, 'nothing\n'), 'broken': (1, 'FAIL\n')}, 'red'),                 # exit fine, required line missing
        ({'good': (0, 'PASS\n'), 'broken': (0, 'PASS\n')}, 'non-discriminating'),     # control passes
        ({'good': (0, 'PASS\n'), 'broken': (1, 'crash\n')}, 'non-discriminating'),    # control fails for the wrong reason
    ]
    with tempfile.TemporaryDirectory() as folder:
        for i, (outcomes, expected) in enumerate(cases):
            summary = run_gates(brief, Path(folder) / str(i), None, HERE, fake_runner(outcomes))
            status = summary['results'][0]['status']
            assert status == expected, (i, status, expected)
            assert summary['green'] == (expected == 'green')
            if expected == 'red':
                assert summary['results'][0]['triage']['class'] == 'gate-miss'
        # A control that states its exit code: a crash (134) is not the stated failure.
        gate2 = {'id': 'G-2', 'cmd': ['good'], 'expect_exit': 0, 'weight': 1, 'control': {'cmd': ['broken'], 'expect': 'fail', 'expect_exit': 1}}
        for j, (outcomes, expected) in enumerate([({'good': (0, 'ok\n'), 'broken': (1, 'absent\n')}, 'green'),
                                                  ({'good': (0, 'ok\n'), 'broken': (134, 'crash\n')}, 'non-discriminating')]):
            summary = run_gates({'ticket': '06', 'gates': [gate2]}, Path(folder) / f'e{j}', None, HERE, fake_runner(outcomes))
            assert summary['results'][0]['status'] == expected, (j, summary['results'][0]['status'])
    print(f'f16_gates: {len(cases) + 2} decision cases (green x2, red x2, non-discriminating x3) behave as specified')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--ticket')
    parser.add_argument('--only', action='append')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--repo', default='.')
    parser.add_argument('--phase', default='f16', help='phase name: the brief is read from phase/NAME, results go to build/NAME-gates')
    parser.add_argument('--dry-run', action='store_true', help='print the wrapped commands, run nothing')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.ticket:
        parser.error('--ticket is required')
    brief = f16_brief.read_from_phase(args.ticket, args.repo, 'phase/' + args.phase, args.phase)
    out = args.out or Path(args.repo) / 'build' / f'{args.phase}-gates' / args.ticket
    if args.dry_run:
        for gate in brief['gates']:
            if args.only and gate['id'] not in args.only:
                continue
            for name, spec, expect in (('gate', gate, gate['expect_exit']), ('control', gate['control'], 0)):
                print(' '.join(wrapped(spec['cmd'], gate.get('weight', 2), f'{name}:{gate["id"]}', out / gate['id'] / name,
                                       expect, gate.get('timeout', 600), HERE, phase=args.phase)))
        return 0
    summary = run_gates(brief, out, args.only, HERE, cwd=str(Path(args.repo).resolve()), phase=args.phase)
    for r in summary['results']:
        print(f'{r["id"]}: {r["status"]}' + (f' ({r["triage"]["class"]})' if 'triage' in r else ''))
    return 0 if summary['green'] else 1


if __name__ == '__main__':
    sys.exit(main())
