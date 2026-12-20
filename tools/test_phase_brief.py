"""Tests of tools/phase_brief.py and of the phase parameter of the F16 tools (F17 ticket 00a).

A plain script, no unittest: it runs every function whose name starts with `test_` (or only the ones named as
arguments), prints one `FAIL <name>: <reason>` line per failing test and a last line `OK` or `FAILED <n>`.
Each test builds its own temporary git repository; none reads the real `.scratch/` folders or the network.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase_brief  # noqa: E402
import f16_brief  # noqa: E402
import f16_ticket_ready  # noqa: E402
import f16_writer_audit  # noqa: E402

BUILDS = {'writer': 'build/f16-writer', 'reference': 'build/f16-reference', 'debug': 'build/f17-debug'}
RULES_TEXT = '# F17 standing writer rules\n\nRULES-MARKER-00a\n\n## Rules\n- one\n'
SRC_A = 'alpha\nbeta\nNEEDLE-ONE gamma\ndelta\nepsilon\nzeta\n'
SRC_DUP = 'TWICE\nx\nTWICE\n'
NPY = ['uv', 'run', '--offline', '--no-project', '--python', '3.13', '--with', 'mitsuba==3.9.1', '--with', 'numpy', 'python', '-I']
TMPS = []


def tmp():
    folder = tempfile.mkdtemp(prefix='pb00a-')
    TMPS.append(folder)
    return Path(folder).resolve()


def git(repo, *args):
    cmd = ['git', '-C', str(repo), '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
           '-c', 'commit.gpgsign=false', *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'git {" ".join(args)}: {result.stderr.strip()}')
    return result.stdout


def commit(repo, subject, body=None):
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', subject if body is None else f'{subject}\n\n{body}')
    return git(repo, 'rev-parse', 'HEAD').strip()


def write(repo, rel, text):
    path = Path(repo) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def ticket(tid, **over):
    obj = {'id': tid, 'title': f'Fixture {tid}', 'epic': 'F17.0', 'kind': 'harness', 'roadmap': [], 'blocked_by': [],
           'needs': [], 'decisions': [], 'lane': 'foundation', 'owns': [], 'anchors': [], 'tests': [], 'gates': [],
           'state': 'frozen'}
    obj.update(over)
    return obj


def ticket_text(obj, body='## Objective\nFixture.\n'):
    return '```json plan-ticket\n' + json.dumps(obj, indent=1) + '\n```\n\n' + body


def tentry(tid, level='L1'):
    return {'id': tid, 'level': level, 'mutant': 'm'}


def make_repo(tickets, rules=RULES_TEXT):
    """tickets: list of (ticket object, body or None). Returns (repo, base sha)."""
    repo = tmp()
    git(repo, 'init', '-q', '-b', 'phase/f17')
    write(repo, 'src/a.txt', SRC_A)
    write(repo, 'src/dup.txt', SRC_DUP)
    if rules is not None:
        write(repo, '.scratch/f17/writer-rules.md', rules)
    for obj, body in tickets:
        write(repo, f'.scratch/f17/tickets/{obj["id"]}-fixture.md', ticket_text(obj) if body is None else ticket_text(obj, body))
    return repo, commit(repo, 'fixture')


def load(repo, tid):
    matches = sorted((Path(repo) / '.scratch/f17/tickets').glob(f'{tid}-*.md'))
    assert len(matches) == 1, f'fixture ticket {tid}: {matches}'
    return phase_brief.load_ticket(str(matches[0]))


def block(repo, base, tid):
    return phase_brief.brief_block(load(repo, tid), base, BUILDS, 'f17')


def cli(repo, tid, base, out, *extra):
    cmd = [sys.executable, '-I', str(HERE / 'phase_brief.py'), 'render', '--phase', 'f17', '--ticket', tid, '--base', base,
           '--repo', str(repo), '--out', str(out), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def gate(gid, level, argv, control_argv, **extra):
    return {'id': gid, 'level': level, 'metric': 'm', 'threshold': 't', 'control': 'c', 'argv': argv, 'control_argv': control_argv,
            'control_expect_exit': 1, **extra}


def blm_gates():
    return [gate('BLM-1', 'L2', ['{APP}', '--frames', '2', '--report', '{OUT}/r.json'],
                 ['{NPY}', 'tools/x.py', '{OUT}/k/control-c', '{APP_DEBUG}'], timeout=600),
            gate('BLM-2', 'L3', ['{PY}', 'tools/x.py'], ['{PY}', 'tools/x.py', '--bad'])]


def gates_by_id(brief):
    return {g['id']: g for g in brief['gates']}


# ---------------------------------------------------------------------------------------------------------------------
# generator tests

def test_00a_anchor_resolves_to_line():
    repo, base = make_repo([])
    line, excerpt = phase_brief.resolve_anchor(str(repo), base, {'file': 'src/a.txt', 'find': 'NEEDLE-ONE', 'why': 'w'})
    assert line == 3, f'line {line}, expected 3'
    for want in ('1: alpha', '3: NEEDLE-ONE gamma', '5: epsilon'):
        assert want in excerpt, f'excerpt lacks {want!r}: {excerpt!r}'
    assert '6: zeta' not in excerpt, 'excerpt holds more than two lines after'
    write(repo, 'src/long.txt', 'a\nb\n' + 'x' * 300 + 'FIND\nd\n')
    base = commit(repo, 'long')
    line, excerpt = phase_brief.resolve_anchor(str(repo), base, {'file': 'src/long.txt', 'find': 'FIND', 'why': 'w'})
    assert line == 3 and 'x' * 161 not in excerpt, 'a line of the excerpt is not cut at 160 characters'


def test_00a_broken_anchor_refuses_the_brief():
    for find, count in (('TWICE', 2), ('ABSENT', 0)):
        obj = ticket('12', anchors=[{'file': 'src/dup.txt', 'find': find, 'why': 'w'}])
        repo, base = make_repo([(obj, None)])
        out = repo / 'brief.md'
        result = cli(repo, '12', base, out)
        assert result.returncode == 1, f'exit {result.returncode} instead of 1 for {find}'
        want = f'anchor broken: src/dup.txt: {find} occurs {count} times at {base}'
        assert want in result.stderr, f'stderr lacks {want!r}: {result.stderr!r}'
        assert not out.exists(), 'a brief file was written for a broken anchor'


def test_00a_block_validates_with_the_brief_parser():
    obj = ticket('09d', owns=['tools/x.py'], gates=[gate('G-1', 'L1', ['{PY}', 'tools/x.py'], ['{PY}', 'tools/x.py', '--bad'])],
                 anchors=[{'file': 'src/a.txt', 'find': 'NEEDLE-ONE', 'why': 'w'}])
    repo, base = make_repo([(obj, None)])
    text = phase_brief.render(str(repo), 'f17', '09d', base, BUILDS)
    brief = f16_brief.parse_text(text)
    assert brief['ticket'] == '09d' and brief['base'] == base and brief['wave'] == 0, brief
    assert brief['allow'] == ['tools/x.py'], brief['allow']
    assert len(brief['gates']) == 1, brief['gates']
    got = brief['gates'][0]
    assert got['cmd'] == ['python3', '-I', 'tools/x.py'], got['cmd']
    assert got['control'] == {'cmd': ['python3', '-I', 'tools/x.py', '--bad'], 'expect': 'fail', 'expect_exit': 1}, got['control']


def test_00a_tests_map_to_ctest_names():
    obj = ticket('12', owns=['tools/test_f17_a.py', 'tools/test_f17_b.py'],
                 tests=[tentry(t) for t in ('F17 12: x', 'F17 12: y', 'f17_12_python', 'test_12_what', 'f17_12_accepts')])
    repo, base = make_repo([(obj, None)])
    got = block(repo, base, '12')['tests']
    want = ['f17_12_doctest', 'f17_12_python', 'f17_12_python_f17_b', 'f17_12_accepts']
    assert got == want, f'{got} != {want}'


def test_00a_red_leaves_out_the_msl_probe_ctests():
    repo, base = make_repo([(ticket('34', tests=[tentry('F17 34: a'), tentry('f17_34_msl_blur')]), None),
                            (ticket('35', tests=[tentry('f17_35_msl_x')]), None)])
    one = block(repo, base, '34')
    assert one['tests'] == ['f17_34_doctest', 'f17_34_msl_blur'], one['tests']
    assert one['red'] == {'kind': 'cpu', 'tests': ['f17_34_doctest']}, one['red']
    two = block(repo, base, '35')
    assert two['red'] == {'kind': 'gpu', 'reason': 'no CPU test: the red is shown by the orchestrator at merge'}, two['red']


def test_00a_probe_ctest_named_in_the_text_must_be_a_test_id():
    body = '## Steps\nStep 2 registers `f17_22_msl_math` with the probe helper.\n'
    repo, base = make_repo([(ticket('22', tests=[tentry('F17 22: a')]), body)])
    out = repo / 'brief.md'
    result = cli(repo, '22', base, out)
    assert result.returncode == 1, f'exit {result.returncode} instead of 1'
    assert 'probe ctest f17_22_msl_math is not a test id' in result.stderr, result.stderr
    listed = ticket('22', tests=[tentry('F17 22: a'), tentry('f17_22_msl_math')])
    repo, base = make_repo([(listed, body)])
    result = cli(repo, '22', base, repo / 'brief.md')
    assert result.returncode == 0, f'a listed probe is refused: {result.stderr}'


def test_00a_protected_list_spares_rehearsal_records():
    fn = getattr(f16_ticket_ready, 'protected', None)
    assert fn is not None, 'no protected(phase)'
    assert fn('f16') == f16_ticket_ready.PROTECTED, 'the f16 list changed'
    patterns = fn('f17')
    for path in ('.scratch/f17/tickets/12-x.md', '.scratch/f17/reviews/12-r1.md', '.scratch/f17/cold-read/12-r1.json',
                 '.scratch/f17/briefs/12.md', '.scratch/f17/conventions.md', '.scratch/f17/epics.json', 'tools/phase_brief.py'):
        assert any(__import__('re').search(p, path) for p in patterns), f'{path} is not protected'
    for path in ('.scratch/f17/briefs/12-report.md', '.scratch/f17/rehearsal/DOF-2.json'):
        hit = [p for p in patterns if __import__('re').search(p, path)]
        assert not hit, f'{path} is protected by {hit}'


def test_00a_gate_argv_without_control_is_refused():
    bad = gate('BLM-1', 'L2', ['{PY}', 'tools/x.py'], None)
    del bad['control_argv']
    repo, base = make_repo([(ticket('12', gates=[bad]), None)])
    result = cli(repo, '12', base, repo / 'brief.md')
    assert result.returncode == 1, f'exit {result.returncode} instead of 1'
    assert 'gate BLM-1: argv without control_argv' in result.stderr, result.stderr
    noexpect = gate('BLM-1', 'L2', ['{PY}', 'tools/x.py'], ['{PY}', 'tools/y.py'])
    del noexpect['control_expect_exit']
    repo, base = make_repo([(ticket('12', gates=[noexpect]), None)])
    result = cli(repo, '12', base, repo / 'brief.md')
    assert result.returncode == 1, f'a control without an expectation exits {result.returncode}'
    plain = {'id': 'NOARG', 'level': 'L1', 'metric': 'm', 'threshold': 't', 'control': 'c'}
    repo, base = make_repo([(ticket('12', gates=[plain]), None)])
    out = repo / 'brief.md'
    result = cli(repo, '12', base, out)
    assert result.returncode == 0, f'a gate without argv is refused: {result.stderr}'
    assert 'gate NOARG: no argv (not runnable from the brief)' in result.stderr, result.stderr
    assert f16_brief.parse_text(out.read_text(encoding='utf-8'))['gates'] == [], 'a gate without argv entered the block'


def test_00a_placeholders_resolve_whole_elements():
    out = 'build/f17-gates/12/BLM-1/out'
    resolve = lambda argv: phase_brief.resolve_argv(argv, BUILDS, out)
    assert resolve(['{PY}', 'tools/x.py']) == ['python3', '-I', 'tools/x.py']
    assert resolve(['{NPY}', 'a']) == NPY + ['a'] and len(resolve(['{NPY}'])) == 12
    assert resolve(['{TESTS}', '-tc=F17 12:*']) == ['build/f16-writer/tests/phosphor_tests', '-tc=F17 12:*']
    assert resolve(['{SYNTAX}']) == ['bash', 'tools/syntax_check_macos.sh', 'build/f16-writer']
    assert resolve(['{ARGS}', 'f.json']) == ['build/f16-writer/tests/launch_args_check', 'f.json']
    assert resolve(['{APP}', '--x']) == ['build/f16-reference/phosphor', '--x']
    assert resolve(['{APP_DEBUG}']) == ['build/f17-debug/phosphor']
    assert resolve(['--keep', 'plain']) == ['--keep', 'plain']
    custom = dict(BUILDS, writer='other/w')
    assert phase_brief.resolve_argv(['{TESTS}'], custom, out) == ['other/w/tests/phosphor_tests']
    try:
        resolve(['--out={OUT}/k'])
    except ValueError as error:
        assert 'unknown placeholder --out={OUT}/k' in str(error), str(error)
    else:
        raise AssertionError('an element with {OUT} not at its start was accepted')


def test_00a_npy_out_and_debug_binary_resolve():
    out = 'build/f17-gates/12/BLM-1/out'
    got = phase_brief.resolve_argv(['{NPY}', 'tools/x.py', '{OUT}/k/control-c', '{APP_DEBUG}'], BUILDS, out)
    assert got == NPY + ['tools/x.py', 'build/f17-gates/12/BLM-1/out/k/control-c', 'build/f17-debug/phosphor'], got
    assert phase_brief.resolve_argv(['{OUT}'], BUILDS, out) == [out]
    assert phase_brief.resolve_argv(['{DEBUG_DIR}', '{DEBUG_DIR}/shaders/p.metallib'], BUILDS, out) == [
        'build/f17-debug', 'build/f17-debug/shaders/p.metallib']


def test_00a_application_gate_runs_under_the_gpu_lock():
    repo, base = make_repo([(ticket('12', gates=blm_gates()), None), (ticket('13', needs=['quiet-window'], gates=blm_gates()), None)])
    one = gates_by_id(block(repo, base, '12'))
    prefix = ['python3', '-I', 'tools/gpu_lock.py']
    assert one['BLM-1']['cmd'] == prefix + ['build/f16-reference/phosphor', '--frames', '2', '--report',
                                              'build/f17-gates/12/BLM-1/out/r.json'], one['BLM-1']['cmd']
    control = one['BLM-1']['control']
    assert control['cmd'] == NPY + ['tools/x.py', 'build/f17-gates/12/BLM-1/out/k/control-c', 'build/f17-debug/phosphor'], control
    assert control['expect'] == 'fail' and control['expect_exit'] == 1, control
    assert one['BLM-2']['cmd'] == ['python3', '-I', 'tools/x.py'], 'a {PY} command was wrapped'
    two = gates_by_id(block(repo, base, '13'))
    assert two['BLM-1']['cmd'][0] == 'build/f16-reference/phosphor', two['BLM-1']['cmd']


def test_00a_weight_two_only_for_a_quiet_window():
    repo, base = make_repo([(ticket('12', gates=blm_gates()), None), (ticket('13', needs=['quiet-window'], gates=blm_gates()), None)])
    one, two = gates_by_id(block(repo, base, '12')), gates_by_id(block(repo, base, '13'))
    assert (one['BLM-1']['weight'], one['BLM-2']['weight']) == (1, 1), 'a gate without quiet-window has weight 2'
    assert (two['BLM-1']['weight'], two['BLM-2']['weight']) == (2, 2), 'a quiet-window L2/L3 gate has not weight 2'
    assert one['BLM-1']['timeout'] == 600 and 'timeout' not in one['BLM-2'], 'timeout is not copied as given'
    assert 'artifacts' not in one['BLM-1'] and 'expect_regex' not in one['BLM-1'], one['BLM-1']
    lone = ticket('14', needs=['quiet-window'], gates=[gate('G-1', 'L1', ['{PY}', 'tools/x.py'], ['{PY}', 'tools/y.py'])])
    repo, base = make_repo([(lone, None)])
    assert block(repo, base, '14')['gates'][0]['weight'] == 1, 'an L1 gate got weight 2'


def test_00a_brief_is_deterministic_and_references_rules():
    obj = ticket('12', owns=['tools/x.py'], gates=blm_gates(), tests=[tentry('F17 12: x')],
                 anchors=[{'file': 'src/a.txt', 'find': 'NEEDLE-ONE', 'why': 'the needle'}])
    repo, base = make_repo([(obj, None)])
    clones = []
    for _ in range(2):
        folder = tmp() / 'clone'
        git(repo, 'clone', '-q', str(repo), str(folder))
        clones.append(folder)
    first = phase_brief.render(str(clones[0]), 'f17', '12', base, BUILDS)
    time.sleep(1.1)
    second = phase_brief.render(str(clones[1]), 'f17', '12', base, BUILDS)
    assert first == second and first, 'the two renders differ'
    digest = hashlib.sha256((repo / '.scratch/f17/writer-rules.md').read_bytes()).hexdigest()
    assert f'Standing rules: .scratch/f17/writer-rules.md sha256 {digest}' in first.splitlines(), 'no Standing rules line'
    assert 'RULES-MARKER-00a' not in first, 'the rules text was copied into the brief'
    for folder in clones + [repo]:
        for form in (str(folder), os.path.realpath(folder)):
            assert form not in first, f'the brief holds the absolute folder {form}'
    assert first.startswith('# Brief 12 — Fixture 12\n'), first[:60]
    assert f'base {base}' in first and '3: NEEDLE-ONE gamma' in first, 'ticket line or anchor excerpt missing'
    assert 'src/a.txt:3 — the needle' in first, 'anchor line missing'
    for held in ('{PY} = python3 -I', '{OUT} = build/f17-gates/12/<gate id>/out'):
        assert held in first, f'Commands section lacks {held!r}'


def test_00a_answer_key_stays_out_of_the_brief():
    body = '## Objective\nFixture.\n\n## Out of scope\nNothing.\n\n## Cold-read answer key\n- KEY-LINE-00a\n'
    repo, base = make_repo([(ticket('12'), body)])
    text = phase_brief.render(str(repo), 'f17', '12', base, BUILDS)
    assert '## Ticket' in text and 'Nothing.' in text, 'the ticket body is missing'
    assert 'Cold-read answer key' not in text and 'KEY-LINE-00a' not in text, 'the answer key reached the brief'
    loaded = load(repo, '12')['body']
    assert 'Cold-read answer key' not in loaded and 'KEY-LINE-00a' not in loaded, 'load_ticket keeps the answer key'
    assert 'Nothing.' in loaded
    plain = '## Objective\nNo key here.\n'
    repo, base = make_repo([(ticket('12'), plain)])
    assert 'No key here.' in load(repo, '12')['body']


# ---------------------------------------------------------------------------------------------------------------------
# phase parameter of the F16 tools

def brief_text(ticket_id, base):
    obj = {'ticket': ticket_id, 'wave': 0, 'base': base, 'allow': [], 'red': {'kind': 'gpu', 'reason': 'fixture'}, 'tests': [], 'gates': []}
    return f'# Brief\n\n```json f16-brief\n{json.dumps(obj)}\n```\n'


def test_00a_phase_default_keeps_f16_paths():
    repo = tmp()
    git(repo, 'init', '-q', '-b', 'phase/f16')
    write(repo, '.scratch/f16/briefs/06.md', brief_text('06', 'a' * 40))
    write(repo, '.scratch/zz/briefs/06.md', brief_text('06', 'b' * 40))
    commit(repo, 'briefs')
    git(repo, 'checkout', '-q', '-b', 'phase/zz')
    write(repo, '.scratch/zz/briefs/06.md', brief_text('06', 'c' * 40))
    commit(repo, 'zz brief')
    assert f16_brief.read_from_phase('06', str(repo))['base'] == 'a' * 40, 'the default phase left the f16 path'
    got = f16_brief.read_from_phase('06', str(repo), 'phase/f16', phase='zz')['base']
    assert got == 'b' * 40, f'phase=zz read {got}'
    cmd = [sys.executable, '-I', str(HERE / 'f16_brief.py'), 'get', 'base', '--from-phase', '06', '--repo', str(repo), '--phase', 'zz']
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.stdout.strip() == json.dumps('c' * 40), f'exit {result.returncode}, stdout {result.stdout!r}, stderr {result.stderr!r}'


SONNET = 'Co-Authored-By: Claude Sonnet 5.5 ' + f16_ticket_ready.CO_AUTHOR[f16_ticket_ready.CO_AUTHOR.rindex(' <') + 1:]


def ready_repo():
    """Phase zz fixture: returns (repo, A) with the repository on branch zz/06 holding one change commit."""
    repo = tmp()
    git(repo, 'init', '-q', '-b', 'phase/zz')
    write(repo, '.gitignore', 'build/\n')
    write(repo, 'src/a.txt', 'one\n')
    for name in ('f16_ticket_ready.py', 'f16_brief.py'):
        write(repo, f'tools/{name}', (HERE / name).read_text(encoding='utf-8'))
    for rel in f16_ticket_ready.CANONICAL_TOOLS:
        write(repo, rel, f'fixture {rel}\n')
    base = commit(repo, 'A')
    write(repo, '.scratch/zz/briefs/06.md', brief_text('06', base).replace('"allow": []', '"allow": ["src/a.txt"]'))
    commit(repo, 'B: brief')
    return repo, base


def change_commit(repo, base, body, extra=None):
    """A fresh branch zz/06 from A with one change commit (the report file is always added)."""
    git(repo, 'checkout', '-q', '-f', '-B', 'zz/06', base)
    write(repo, 'src/a.txt', 'two\n')
    write(repo, '.scratch/zz/briefs/06-report.md', 'report\n')
    for rel, text in (extra or {}).items():
        write(repo, rel, text)
    return commit(repo, '06: change', body)


def brief_of(base, allow=('src/a.txt',)):
    return {'ticket': '06', 'wave': 0, 'base': base, 'allow': list(allow), 'red': {'kind': 'gpu', 'reason': 'fixture'},
            'tests': [], 'gates': []}


def test_00a_ready_run_reads_the_phase():
    repo, base = ready_repo()
    brief = brief_of(base)
    change_commit(repo, base, SONNET)
    assert f16_ticket_ready.run_ready(repo, '06', brief, skip_build=True, phase='zz') == 0, 'a green change is refused'
    assert (repo / 'build/zz-ready/ready.json').exists(), 'no ready.json in build/zz-ready'
    assert not (repo / 'build/f16-ready').exists(), 'build/f16-ready was created for phase zz'
    assert f16_ticket_ready.red_record(repo, '06', 'zz') == repo / 'build/zz-ready/red-06.json', 'red_record ignores the phase'
    assert f16_ticket_ready.run_ready(repo, '06', brief, skip_build=True) == 1, 'the default phase accepted branch zz/06'
    change_commit(repo, base, SONNET, {'.scratch/zz/tickets/06-x.md': 'x\n'})
    wide = brief_of(base, ('src/a.txt', '.scratch/zz/tickets/06-x.md'))
    assert f16_ticket_ready.run_ready(repo, '06', wide, skip_build=True, phase='zz') == 1, 'a protected path was accepted'
    triage = json.loads((repo / 'build/zz-ready/triage.json').read_text())
    assert '.scratch/zz/tickets/06-x.md: protected path' in triage['evidence'], triage
    change_commit(repo, base, 'Co-Authored-By: Claude Sonnet 5.5 <someone>')
    assert f16_ticket_ready.run_ready(repo, '06', brief, skip_build=True, phase='zz') == 1, 'another address was accepted'
    assert json.loads((repo / 'build/zz-ready/triage.json').read_text())['item'] == 'hygiene'


def test_00a_ready_command_line_reads_the_phase_branch():
    repo, base = ready_repo()
    change_commit(repo, base, SONNET)
    env = {k: v for k, v in os.environ.items() if not k.startswith('F16_READY')}
    for extra in ([], ['--canonical']):
        cmd = [sys.executable, '-I', str(HERE / 'f16_ticket_ready.py'), '06', '--repo', str(repo), '--phase', 'zz', '--skip-build', *extra]
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert result.returncode == 0, f'{extra}: exit {result.returncode}: {result.stdout[-300:]} {result.stderr[-300:]}'
        assert 'f16_ticket_ready 06: GREEN' in result.stdout, f'{extra}: {result.stdout!r}'


def test_00a_audit_snapshot_keeps_the_phase():
    repo, base = ready_repo()
    change_commit(repo, base, SONNET)
    folder = tmp()
    first, second = str(folder / 'one.json'), str(folder / 'two.json')
    common = ['--slot', str(repo), '--ticket', '06', '--phase-worktree', str(repo), '--main-checkout', str(repo)]
    assert f16_writer_audit.main(['snapshot', '--phase', 'zz', *common, '--out', first]) == 0
    assert f16_writer_audit.main(['snapshot', *common, '--out', second]) == 0
    snaps = [json.loads(Path(p).read_text()) for p in (first, second)]
    assert snaps[0].get('phase') == 'zz', f'phase {snaps[0].get("phase")!r} in the first snapshot'
    assert snaps[1].get('phase') == 'f16', f'phase {snaps[1].get("phase")!r} in the second snapshot'
    gset = str(HERE / 'f16_gpu_process_set.json')
    items = [[f['item'] for f in f16_writer_audit.check(s, base, None, None, None, gset)] for s in snaps]
    assert 'slot-branch' not in items[0], f'branch zz/06 refused under phase zz: {items[0]}'
    assert 'slot-branch' in items[1], f'branch zz/06 accepted under phase f16: {items[1]}'


# ---------------------------------------------------------------------------------------------------------------------

def main(argv):
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f)]
    if argv:
        known = dict(tests)
        tests = [(n, known[n]) for n in argv if n in known]
    failed = [n for n in argv if n not in dict(tests)]
    for name in failed:
        print(f'FAIL {name}: no such test')
    for name, fn in tests:
        try:
            fn()
        except (Exception, SystemExit) as error:
            reason = str(error) if isinstance(error, AssertionError) else f'{type(error).__name__}: {error}'
            print(f'FAIL {name}: {reason.splitlines()[0][:300] if reason else "(no message)"}')
            failed.append(name)
    for folder in TMPS:
        shutil.rmtree(folder, ignore_errors=True)
    print('OK' if not failed else f'FAILED {len(failed)}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
