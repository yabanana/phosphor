#!/usr/bin/env python3
"""F16-B0: the ready script of a ticket (b0-spec §5.2; writer-protocol §5).

Writers run it for feedback; the BINDING run is Opus's at merge: `--canonical` re-executes the phase/f16 copy of this
file from a temporary directory together with the phase/f16 copies of the checking tools (CANONICAL_TOOLS: the trap
lint, the tidy diff and their rules), never the writer slot's copies (the slot is cut at the brief base and misses later
harness fixes: found at wave 3).  The builds and the syntax check run the slot's scripts, because they build the slot.

Items, in order (the first failing item stops the run and is triaged):
  1 scope       clean tree, branch f16/<id>, brief base is an ancestor; the diff touches only the brief's `allow`
                files, `allow_section` regions, `allow_test_change` hunks and the report file; protected paths never;
                existing test files are append-only outside `allow_test_change`
  2 tests       no weakening: no skip marker or removed assertion added outside `allow_test_change`; every test the
                brief names is registered (ctest -N) and executed (junit, not skipped)
  3 lint        tools/f16_trap_lint.sh and tools/f16_tidy_diff.sh on the lines the diff adds
  4 build       tools/f16_build.sh f16-writer and f16-writer-asan (through the heavy lock)
  5 ctest       both builds with junit; failures are compared with the brief's base_red / deferred_to_merge
  6 shaders     the f16-writer build compiles the metallib when shaders/ changed: every changed shaders/*.metal|.h|.inc
                must be older than build/f16-writer/shaders/phosphor.metallib (a missing build dependency left it stale
                once: writer 44c); the macOS metal_syntax_check emulation when tools/syntax_check_macos.sh exists (01a)
  7 hygiene     every commit subject starts with the ticket id and carries the co-author line; the red evidence
                (`--red` run recorded in build/f16-ready/red-<id>.json, labelled with the ticket, at an ancestor commit)
                and those cases green now.  One record per ticket: two tickets on one slot shared red.json and the second
                `--red` erased the first ticket's evidence (wave 4, residue W4-R8); a legacy red.json is ignored

  python3 -I tools/f16_ticket_ready.py ID [--repo DIR] [--phase NAME] [--red] [--canonical] [--skip-build] [--self-test]
Exit 0 and build/f16-ready/ready.json when green; exit 1 and build/f16-ready/triage.json otherwise.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_brief  # noqa: E402

PROTECTED = [r'^\.scratch/f16/(decisions|issues)/', r'^\.scratch/f16/briefs/(?!.*-report\.md$)', r'^build/reference',
             r'^tools/testdata/.*threshold', r'^tools/f16_thresholds\.json$', r'^shaders/pipelines\.mtl4-json$',
             r'^docs/ROADMAP\.md$', r'^CLAUDE\.md$', r'^tools/f16_ticket_ready\.(py|sh)$', r'^tools/f16_writer_audit\.py$',
             r'^tools/f16_triage', r'^tools/f16_collect\.py$', r'^tools/f16_gates\.py$', r'^tools/f16_brief\.py$',
             r'^tools/semgrep/', r'^tools/clang-tidy/', r'^CMakePresets\.json$', r'^\.claude/', r'^tools/heavy_lock\.py$',
             r'^tools/f16_build\.sh$', r'^tools/gpu_process_watch\.py$', r'^tools/f16_gpu_process_set\.json$']
TEST_FILE = re.compile(r'^(tests/.*\.(cpp|h|py|cmake)|tools/test_[^/]*\.py|tests/CMakeLists\.txt)$')
SKIP_MARKER = re.compile(r'DOCTEST_SKIP|doctest::skip|\bskip\s*\(\s*true|SKIP_RETURN_CODE|unittest\.skip|@skip|^\s*#\s*if\s+0\b|\bWARN(_[A-Z]+)?\s*\(')
ASSERTION = re.compile(r'\b(CHECK|REQUIRE|CHECK_[A-Z_]+|REQUIRE_[A-Z_]+|assert[A-Za-z]*|static_assert)\b')
CO_AUTHOR = 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>'


def protected(phase='f16'):
    """The paths no writer diff may touch.  Another phase also protects its planning files and the brief generator.

    The rehearsal folder of a phase is not listed: its records belong to the tickets that own them."""
    if phase == 'f16':
        return PROTECTED
    name = re.escape(phase)
    return PROTECTED + [rf'^\.scratch/{name}/(tickets|reviews|cold-read)/', rf'^\.scratch/{name}/briefs/(?!.*-report\.md$)',
                        rf'^\.scratch/{name}/(method|conventions|decisions|writer-rules|TEMPLATE)\.md$',
                        rf'^\.scratch/{name}/epics\.json$', r'^tools/phase_(plan|brief|status)\.py$']


def co_author_present(body, phase='f16'):
    """F16 commits carry the exact CO_AUTHOR line; other phases accept any Claude model with the same address."""
    if phase == 'f16':
        return CO_AUTHOR in body
    address = CO_AUTHOR[CO_AUTHOR.rindex(' <') + 1:]
    return any(line.startswith('Co-Authored-By: Claude ') and line.endswith(address) for line in body.splitlines())


SHADER_INPUT = re.compile(r'^shaders/.*\.(metal|h|inc)$')
WRITER_METALLIB = 'build/f16-writer/shaders/phosphor.metallib'


def red_record(repo, ticket, phase='f16'):
    """The red evidence of one ticket.  Per ticket, not per slot (W4-R8: ticket 30's `--red` on slot B overwrote 36's)."""
    return Path(repo) / f'build/{phase}-ready' / f'red-{ticket}.json'


def stale_shader_inputs(repo, paths, metallib=WRITER_METALLIB):
    """Changed shader inputs that are newer than the built metallib (all of them when it is missing).  A shader input
    that is not a build dependency of the metallib leaves it stale while the build reports nothing to do: found by
    writer 44c (shaders/*.inc were not dependencies, so the ready run never compiled the fix)."""
    inputs = [p for p in paths if SHADER_INPUT.match(p) and (Path(repo) / p).exists()]
    lib = Path(repo) / metallib
    if not inputs or not lib.exists():
        return inputs
    built = lib.stat().st_mtime_ns
    return [p for p in inputs if (Path(repo) / p).stat().st_mtime_ns > built]


CANONICAL_TOOLS = ['tools/f16_trap_lint.sh', 'tools/semgrep/phosphor-traps.yml', 'tools/f16_tidy_diff.sh',
                   'tools/clang-tidy/f16.clang-tidy']


def materialize_tools(repo, phase_ref, dest):
    """Write the phase_ref copies of CANONICAL_TOOLS under dest/tools; return dest/tools."""
    for rel in CANONICAL_TOOLS:
        text = subprocess.run(['git', '-C', str(repo), 'show', f'{phase_ref}:{rel}'], capture_output=True, text=True, check=True).stdout
        target = Path(dest) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return Path(dest) / 'tools'


def checking_tool(name):
    """The path of a checking tool: the canonical phase copy when F16_READY_TOOLS is set, else the repository's."""
    tools = os.environ.get('F16_READY_TOOLS')
    return str(Path(tools) / name) if tools else f'tools/{name}'


def junit_outcome(path):
    """(failed, skipped, executed) test-name sets from a CTest --output-junit file.

    CTest writes status="fail" with a <failure> child for a failed test, <skipped> (status "notrun") for a test that exited
    with its SKIP_RETURN_CODE, and status "notrun" without <skipped> for a test that could not start (a failure)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    suite = root if root.tag == 'testsuite' else root.find('testsuite')
    failed, skipped, executed = set(), set(), set()
    for case in suite.findall('testcase') if suite is not None else []:
        name, status, tags = case.get('name'), case.get('status'), {k.tag for k in case}
        if 'skipped' in tags:
            skipped.add(name)
        elif status == 'fail' or 'failure' in tags or 'error' in tags or status == 'notrun':
            failed.add(name)
            executed.add(name)
        else:
            executed.add(name)
    return failed, skipped, executed


def progress(message):
    print(f'f16_ticket_ready: {time.strftime("%H:%M:%S")} {message}', flush=True)


class Ready:
    def __init__(self, repo, ticket, brief, out, runner=None, phase='f16'):
        self.repo, self.ticket, self.brief, self.out = Path(repo), ticket, brief, Path(out)
        self.phase = phase
        self.run = runner or (lambda cmd, **kw: subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True, **kw))
        self.items = []

    def git(self, *args):
        result = self.run(['git', *args])
        if result.returncode != 0:
            raise RuntimeError(f'git {" ".join(args)}: {result.stderr.strip()}')
        return result.stdout

    def fail(self, item, cls, message, evidence=()):
        self.items.append({'item': item, 'passed': False, 'message': message})
        return {'class': cls, 'item': item, 'message': message, 'evidence': list(evidence), 'ticket': self.ticket,
                'owner': 'writer' if cls not in ('writer-violation',) else 'opus'}

    def ok(self, item, message=''):
        self.items.append({'item': item, 'passed': True, 'message': message})

    # ---- item 1 --------------------------------------------------------------------------------------------
    def changed_hunks(self):
        """{path: [(old_start, old_len, new_start, new_len, removed_lines, added_lines)]} of base..HEAD."""
        diff = self.git('diff', '--no-color', '-U0', f'{self.brief["base"]}..HEAD')
        files, path, old, hunk = {}, None, None, None
        for line in diff.splitlines():
            if line.startswith('--- '):
                old = None if line[4:] == '/dev/null' else line[6:]
            elif line.startswith('+++ '):
                path = old if line[4:] == '/dev/null' else line[6:]   # a deleted file keeps its old path
            elif line.startswith('@@'):
                m = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
                hunk = [int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1), [], []]
                files.setdefault(path, []).append(hunk)
            elif hunk is not None and line.startswith('-') and not line.startswith('---'):
                hunk[4].append(line[1:])
            elif hunk is not None and line.startswith('+') and not line.startswith('+++'):
                hunk[5].append(line[1:])
        names = self.git('diff', '--name-only', f'{self.brief["base"]}..HEAD').split()
        for name in names:
            files.setdefault(name, [])
        return files

    def section_ranges(self, path, marker):
        text = (self.repo / path).read_text(errors='replace').splitlines()
        ranges, start = [], None
        for number, line in enumerate(text, 1):
            if re.search(rf'{re.escape(marker)}\s+begin\b', line):
                start = number
            elif start is not None and re.search(rf'{re.escape(marker)}\s+end\b', line):
                ranges.append((start, number))
                start = None
        return ranges

    def check_scope(self):
        status = self.git('status', '--porcelain', '--untracked-files=normal')
        if status.strip():
            return self.fail('scope', 'writer-violation', 'the slot has uncommitted changes', [status[:2000]])
        ignored = [p for p in self.git('ls-files', '--others', '--ignored', '--exclude-standard').splitlines()
                   if not re.match(r'^(build/|.*__pycache__/|CMakeUserPresets\.json$|\.DS_Store$)', p)]
        if ignored:   # a test that passes only because of a file git ignores (found in B0: tools/testdata/triage/build-error)
            return self.fail('scope', 'writer-violation', f'{len(ignored)} ignored file(s) outside build/ that the commit lacks', ignored[:50])
        branch = self.git('branch', '--show-current').strip()
        if branch != f'{self.phase}/{self.ticket}':
            return self.fail('scope', 'writer-violation', f'branch {branch!r}, expected {self.phase}/{self.ticket}')
        if self.run(['git', 'merge-base', '--is-ancestor', self.brief['base'], 'HEAD']).returncode != 0:
            return self.fail('scope', 'writer-violation', f'brief base {self.brief["base"]} is not an ancestor of HEAD')
        allow = set(self.brief['allow']) | {f'.scratch/{self.phase}/briefs/{self.ticket}-report.md'}
        sections = {}
        for sec in self.brief.get('allow_section', []):
            sections.setdefault(sec['file'], []).append(sec['marker'])
        test_changes = {}
        for change in self.brief.get('allow_test_change', []):
            a, _, b = str(change['lines']).partition('-')
            test_changes.setdefault(change['file'], []).append((int(a), int(b or a)))
        problems = []
        protected_paths = protected(self.phase)
        for path, hunks in self.changed_hunks().items():
            if path is None:
                continue
            if any(re.search(p, path) for p in protected_paths):
                problems.append(f'{path}: protected path')
                continue
            if path in sections:
                ranges = [r for m in sections[path] for r in self.section_ranges(path, m)]
                for h in hunks:
                    lo, hi = h[2], h[2] + max(h[3], 1) - 1
                    if not any(a < lo and hi < b for a, b in ranges):
                        problems.append(f'{path}:{lo}-{hi}: change outside the allowed sections {sections[path]}')
            elif path not in allow:
                problems.append(f'{path}: not in the brief allow list')
                continue
            existed = self.run(['git', 'cat-file', '-e', f'{self.brief["base"]}:{path}']).returncode == 0
            if existed and TEST_FILE.match(path):
                for h in hunks:
                    if h[4]:   # removed or modified lines in an existing test file
                        lo, hi = h[0], h[0] + max(h[1], 1) - 1
                        if not any(a <= lo and hi <= b for a, b in test_changes.get(path, [])):
                            problems.append(f'{path}:{lo}-{hi} (base lines): existing test lines changed outside allow_test_change')
        if problems:
            return self.fail('scope', 'writer-violation', f'{len(problems)} scope problem(s)', problems)
        self.ok('scope')
        return None

    # ---- item 2 (static part; the registration/execution part runs after ctest) ------------------------------
    def check_weakening(self):
        test_changes = {c['file'] for c in self.brief.get('allow_test_change', [])}
        problems = []
        for path, hunks in self.changed_hunks().items():
            if path is None or not TEST_FILE.match(path) or path in test_changes:
                continue
            for h in hunks:
                for line in h[5]:
                    if SKIP_MARKER.search(line):
                        problems.append(f'{path}: added skip/weakening marker: {line.strip()[:120]}')
                for line in h[4]:
                    if ASSERTION.search(line):
                        problems.append(f'{path}: removed assertion: {line.strip()[:120]}')
        if problems:
            return self.fail('tests', 'writer-violation', 'test weakening', problems)
        self.ok('tests', 'no weakening markers')
        return None

    # ---- items 3-6 -------------------------------------------------------------------------------------------
    def tool(self, item, cmd, cls):
        progress(f'{item}: {" ".join(map(str, cmd[:3]))}')
        result = self.run(cmd)
        log = self.out / f'{item}.log'
        log.write_text((result.stdout or '') + (result.stderr or ''))
        if result.returncode != 0:
            return self.fail(item, cls, f'{" ".join(map(str, cmd[:3]))}… exit {result.returncode}', [str(log)])
        self.ok(item)
        return None

    def ctest(self, build, label, regex=None):
        junit = self.out / f'ctest-{label}.xml'
        junit.unlink(missing_ok=True)
        cmd = ['ctest', '--test-dir', build, '--output-junit', str(junit.resolve()), '-j', '4', '--output-on-failure']
        if regex:
            cmd += ['-R', regex]
        result = self.run(cmd)
        (self.out / f'ctest-{label}.log').write_text((result.stdout or '') + (result.stderr or ''))
        listed = set(re.findall(r'Test\s+#\d+:\s+(\S+)', self.run(['ctest', '--test-dir', build, '-N']).stdout or ''))
        if not junit.exists():
            return result.returncode, {f'<ctest {label} produced no junit>'}, set(), listed
        failed, skipped, executed = junit_outcome(junit)
        return result.returncode, failed, executed, listed

    def check_ctest(self, red_mode=False):
        allowed = set(self.brief.get('base_red', []))
        deferred = {t for d in self.brief.get('deferred_to_merge', []) for t in d['tests']}
        all_failed, listed_all, executed_all = set(), set(), set()
        # Release: every registered test. ASan: only the compiled test executable (sanitizers instrument compiled code;
        # the Python tests already ran in the Release pass).
        for build, label, regex in (('build/f16-writer', 'release', None), ('build/f16-writer-asan', 'asan', '^phosphor_tests$')):
            progress(f'ctest {label}')
            code, failed, executed, listed = self.ctest(build, label, regex)
            all_failed |= failed
            listed_all |= listed
            executed_all |= executed
        if red_mode:
            return all_failed
        missing = [t for t in self.brief['tests'] if t not in listed_all]
        if missing:
            return self.fail('tests', 'test-failure', f'tests named by the brief are not registered: {missing}')
        not_run = [t for t in self.brief['tests'] if t not in executed_all]
        if not_run:
            return self.fail('tests', 'test-failure', f'tests named by the brief were skipped or not run: {not_run}')
        unexpected = sorted(all_failed - allowed - deferred)
        if unexpected:
            return self.fail('ctest', 'test-failure', f'failing tests: {unexpected}',
                             [str(self.out / 'ctest-release.log'), str(self.out / 'ctest-asan.log')])
        self.ok('ctest', f'deferred to merge: {sorted(all_failed & deferred)}; base red: {sorted(all_failed & allowed)}')
        return None

    def check_shaders(self):
        changed = self.git('diff', '--name-only', f'{self.brief["base"]}..HEAD').split()
        stale = stale_shader_inputs(self.repo, changed)
        if stale:
            return self.fail('shaders', 'build-error', f'{WRITER_METALLIB} is older than {len(stale)} changed shader input(s) after the '
                             'build: a missing build dependency (cmake/App.cmake PHOSPHOR_SHADER_HEADERS) or a missing metallib', stale)
        if (self.repo / 'tools/syntax_check_macos.sh').exists():
            return self.tool('shaders', ['bash', 'tools/syntax_check_macos.sh'], 'build-error')
        self.ok('shaders', 'metallib compiled by the f16-writer build; syntax emulation absent until ticket 01a')
        return None

    # ---- item 7 ----------------------------------------------------------------------------------------------
    def check_hygiene(self):
        log = self.git('log', '--format=%H%x00%s%x00%B%x1e', f'{self.brief["base"]}..HEAD')
        problems = []
        for entry in filter(None, (e.strip() for e in log.split('\x1e'))):
            sha, subject, body = entry.split('\x00', 2)
            if not re.match(rf'^{re.escape(self.ticket)}\b', subject):
                problems.append(f'{sha[:10]}: subject does not start with {self.ticket}: {subject[:80]}')
            if not co_author_present(body, self.phase):
                problems.append(f'{sha[:10]}: missing co-author line')
        red = self.brief['red']
        if red['kind'] == 'cpu':
            red_file = red_record(self.repo, self.ticket, self.phase)
            if not red_file.exists():
                problems.append(f'no red evidence {red_file.relative_to(self.repo)}: run the ready script with --red at the commit '
                                'that adds the tests (a legacy per-slot red.json is not read)')
            else:
                evidence = json.loads(red_file.read_text())
                if evidence.get('ticket') != self.ticket:
                    problems.append(f'red evidence {red_file.name} is labelled ticket {evidence.get("ticket")!r}, not {self.ticket}')
                if self.run(['git', 'merge-base', '--is-ancestor', evidence['sha'], 'HEAD']).returncode != 0:
                    problems.append(f'red evidence {evidence["sha"][:10]} is not an ancestor of HEAD')
                if not set(red['tests']) <= set(evidence['failing']):
                    problems.append(f'red evidence lacks {sorted(set(red["tests"]) - set(evidence["failing"]))}')
        if problems:
            return self.fail('hygiene', 'writer-violation', f'{len(problems)} hygiene problem(s)', problems)
        self.ok('hygiene')
        return None


def run_ready(repo, ticket, brief, red=False, skip_build=False, runner=None, phase='f16'):
    out = Path(repo) / f'build/{phase}-ready'
    out.mkdir(parents=True, exist_ok=True)
    r = Ready(repo, ticket, brief, out, runner, phase)
    started = time.time()
    start_head = r.git('rev-parse', 'HEAD').strip()

    def head_moved():
        # Found by the B0 writer: a commit made while --red was still running recorded the code commit as the red one.
        now = r.git('rev-parse', 'HEAD').strip()
        return None if now == start_head else f'HEAD moved from {start_head[:10]} to {now[:10]} during the run; rerun at a fixed commit'
    steps = [r.check_scope, r.check_weakening]
    if not skip_build:
        steps += [lambda: r.tool('lint', ['bash', checking_tool('f16_trap_lint.sh'), '--base', brief['base']], 'lint'),
                  lambda: r.tool('tidy', ['bash', checking_tool('f16_tidy_diff.sh'), '--base', brief['base'], '--build-dir', 'build/f16-writer'], 'lint'),
                  lambda: r.tool('build', ['bash', 'tools/f16_build.sh', 'f16-writer'], 'build-error'),
                  lambda: r.tool('build', ['bash', 'tools/f16_build.sh', 'f16-writer-asan'], 'build-error')]
    if red:
        red_steps = [r.check_scope]
        if not skip_build:
            red_steps += [lambda: r.tool('build', ['bash', 'tools/f16_build.sh', 'f16-writer'], 'build-error'),
                          lambda: r.tool('build', ['bash', 'tools/f16_build.sh', 'f16-writer-asan'], 'build-error')]
        for step in red_steps:
            verdict = step()
            if verdict:
                print(f'f16_ticket_ready --red: cannot record red evidence: {verdict["item"]}: {verdict["message"]}')
                return 1
        failing = sorted(r.check_ctest(red_mode=True)) if not skip_build else []
        moved = head_moved()
        if moved:
            print(f'f16_ticket_ready --red: {moved}')
            return 1
        sha = start_head
        wanted = set(brief['red'].get('tests', []))
        red_record(repo, ticket, phase).write_text(json.dumps({'ticket': ticket, 'sha': sha, 'failing': failing}, indent=2) + '\n')
        missing = sorted(wanted - set(failing))
        print(f'f16_ticket_ready --red: recorded {len(failing)} failing tests at {sha[:10]}' + (f'; NOT red: {missing}' if missing else ''))
        return 1 if missing else 0
    if not skip_build:
        steps += [r.check_ctest, r.check_shaders]
    steps += [r.check_hygiene]
    for step in steps:
        verdict = step()
        if verdict:
            (out / 'triage.json').write_text(json.dumps(verdict, indent=2) + '\n')
            (out / 'ready.json').unlink(missing_ok=True)
            print(f'f16_ticket_ready {ticket}: RED at {verdict["item"]} ({verdict["class"]}): {verdict["message"]}')
            for e in verdict['evidence'][:20]:
                print('  ', e)
            return 1
    moved = head_moved()
    if moved:
        verdict = r.fail('hygiene', 'writer-violation', moved)
        (out / 'triage.json').write_text(json.dumps(verdict, indent=2) + '\n')
        print(f'f16_ticket_ready {ticket}: RED: {moved}')
        return 1
    head = start_head
    (out / 'ready.json').write_text(json.dumps({'ticket': ticket, 'head': head, 'green': True, 'items': r.items,
                                                'seconds': round(time.time() - started, 1)}, indent=2) + '\n')
    (out / 'triage.json').unlink(missing_ok=True)
    print(f'f16_ticket_ready {ticket}: GREEN at {head[:10]}')
    return 0


def self_test():
    """Scope, weakening and hygiene checks on a throwaway repository (no builds), and the CTest junit reading."""
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder) / 'ctest.xml'
        xml.write_text('<?xml version="1.0"?><testsuite tests="4">'
                       '<testcase name="ok" status="run"><system-out/></testcase>'
                       '<testcase name="bad" status="fail"><failure message="x"/><system-out/></testcase>'
                       '<testcase name="skip77" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/><system-out/></testcase>'
                       '<testcase name="missing" status="notrun"><system-out/></testcase></testsuite>')
        failed, skipped, executed = junit_outcome(xml)
        assert failed == {'bad', 'missing'} and skipped == {'skip77'} and 'skip77' not in executed and 'ok' in executed, (failed, skipped)
    with tempfile.TemporaryDirectory() as folder:
        repo = Path(folder)
        (repo / 'shaders').mkdir()
        lib = repo / WRITER_METALLIB
        lib.parent.mkdir(parents=True)
        names = ['shaders/a.inc', 'shaders/b.metal', 'shaders/c.h', 'shaders/pipelines.mtl4-json']
        for name in names:
            (repo / name).write_text('x\n')
            os.utime(repo / name, (900, 900))
        lib.write_text('lib\n')
        os.utime(lib, (1000, 1000))
        changed = names + ['src/x.cpp', 'shaders/deleted.h']
        assert stale_shader_inputs(repo, changed) == [], 'inputs older than the metallib are fresh'
        os.utime(repo / 'shaders/pipelines.mtl4-json', (1100, 1100))
        assert stale_shader_inputs(repo, changed) == [], 'the archive script is not a metallib input'
        os.utime(repo / 'shaders/a.inc', (1100, 1100))
        assert stale_shader_inputs(repo, changed) == ['shaders/a.inc'], 'negative control accepted: stale metallib (44c case)'
        lib.unlink()
        assert stale_shader_inputs(repo, changed) == names[:3], 'negative control accepted: missing metallib'
    with tempfile.TemporaryDirectory() as folder:
        repo = Path(folder)
        g = lambda *a: subprocess.run(['git', *a], cwd=repo, check=True, capture_output=True, text=True).stdout
        g('init', '-q', '-b', 'phase/f16')
        g('config', 'user.email', 'test@example.invalid')
        g('config', 'user.name', 'test')
        (repo / 'src').mkdir()
        (repo / 'tests').mkdir()
        (repo / 'src/a.cpp').write_text('int a;\n// lane begin\nint b;\n// lane end\nint c;\n')
        (repo / 'tests/test_a.cpp').write_text('CHECK(a == 1);\nCHECK(b == 2);\n')
        (repo / '.gitignore').write_text('build/\n')
        (repo / 'docs').mkdir()
        (repo / 'docs/ROADMAP.md').write_text('x\n')
        g('add', '-A')
        g('commit', '-q', '-m', 'base')
        base = g('rev-parse', 'HEAD').strip()
        brief = {'ticket': '06', 'wave': 6, 'base': base, 'allow': ['tests/test_a.cpp'],
                 'allow_section': [{'file': 'src/a.cpp', 'marker': 'lane'}],
                 'red': {'kind': 'gpu', 'reason': 'test'}, 'tests': [], 'gates': []}

        def attempt(edits, subject='06: change', branch='f16/06', extra=None):
            g('checkout', '-q', '-f', '-B', branch, base)
            g('clean', '-q', '-fd', '-e', 'build')
            for path, text in edits.items():
                (repo / path).write_text(text)
            g('add', '-A')
            g('commit', '-q', '-m', f'{subject}\n\n{CO_AUTHOR}')
            return run_ready(repo, '06', {**brief, **(extra or {})}, skip_build=True)

        ok_edit = {'src/a.cpp': 'int a;\n// lane begin\nint b2;\n// lane end\nint c;\n', 'tests/test_a.cpp': 'CHECK(a == 1);\nCHECK(b == 2);\nCHECK(c == 3);\n'}
        assert attempt(ok_edit) == 0, 'a valid change must be green'
        cases = {
            'outside section': {'src/a.cpp': 'int a2;\n// lane begin\nint b;\n// lane end\nint c;\n'},
            'not allowed file': {'src/new.cpp': 'int z;\n'},
            'protected path': {'docs/ROADMAP.md': 'y\n'},
            'removed assertion': {'tests/test_a.cpp': 'CHECK(a == 1);\n'},
            'weakened to WARN': {'tests/test_a.cpp': 'CHECK(a == 1);\nWARN(b == 2);\n'},
            'skip marker added': {'tests/test_a.cpp': 'CHECK(a == 1);\nCHECK(b == 2);\n#if 0\nCHECK(c);\n#endif\n'},
        }
        for name, edits in cases.items():
            assert attempt(edits) == 1, f'negative control accepted: {name}'
        assert attempt(ok_edit, subject='wrong subject') == 1, 'negative control accepted: commit subject'
        assert attempt(ok_edit, branch='f16/07') == 1, 'negative control accepted: wrong branch'
        allowed_change = {'tests/test_a.cpp': 'CHECK(a == 1);\nCHECK(b == 22);\n'}
        assert attempt(allowed_change) == 1, 'changing an existing test line needs allow_test_change'
        assert attempt(allowed_change, extra={'allow_test_change': [{'file': 'tests/test_a.cpp', 'lines': '2', 'reason': 'r'}]}) == 0
        # HEAD moving during the run is refused (red evidence and green verdicts name the commit they checked).
        attempt(ok_edit)
        real_run = subprocess.run
        calls = {'n': 0}
        def moving_runner(cmd, **kw):
            result = real_run(cmd, cwd=repo, capture_output=True, text=True, **kw)
            if cmd[:2] == ['git', 'log']:      # the hygiene item: commit in between, as the B0 writer did
                calls['n'] += 1
                if calls['n'] == 1:
                    (repo / 'tests/test_a.cpp').write_text('CHECK(a == 1);\nCHECK(b == 2);\nCHECK(c == 3);\nCHECK(d == 4);\n')
                    g('commit', '-q', '-am', f'06: more\n\n{CO_AUTHOR}')
            return result
        assert run_ready(repo, '06', brief, skip_build=True, runner=moving_runner) == 1, 'negative control accepted: HEAD moved'
        g('checkout', '-q', '-f', '-B', 'f16/06', base)
        (repo / 'build-fixture').mkdir()
        (repo / '.gitignore').write_text('build/\nbuild-*/\n')
        g('add', '.gitignore')
        g('commit', '-q', '-m', f'06: ignore rule\n\n{CO_AUTHOR}')
        (repo / 'build-fixture' / 'data.json').write_text('{}')
        assert run_ready(repo, '06', {**brief, 'allow': brief['allow'] + ['.gitignore']}, skip_build=True) == 1, 'negative control accepted: ignored fixture'
        (repo / 'build-fixture' / 'data.json').unlink()
        (repo / 'build-fixture').rmdir()
        (repo / 'src/a.cpp').write_text('dirty\n')
        assert run_ready(repo, '06', brief, skip_build=True) == 1, 'negative control accepted: dirty tree'
        # Canonical tools: the phase copy wins over the slot branch's copy (wave 3: a tidy fix on phase/f16 was ignored).
        g('checkout', '-q', '-f', 'phase/f16')
        for rel in CANONICAL_TOOLS:
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(f'phase {rel}\n')
        g('add', '-A')
        g('commit', '-q', '-m', 'phase tools')
        g('checkout', '-q', '-f', '-B', 'f16/06', base)
        for rel in CANONICAL_TOOLS:
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(f'slot {rel}\n')
        tools = materialize_tools(repo, 'phase/f16', Path(folder) / 'canon')
        for rel in CANONICAL_TOOLS:
            assert (tools.parent / rel).read_text() == f'phase {rel}\n', f'canonical tool not from phase: {rel}'
        old = os.environ.get('F16_READY_TOOLS')
        os.environ['F16_READY_TOOLS'] = str(tools)
        assert checking_tool('f16_tidy_diff.sh') == str(tools / 'f16_tidy_diff.sh'), 'canonical tidy path'
        del os.environ['F16_READY_TOOLS']
        assert checking_tool('f16_tidy_diff.sh') == 'tools/f16_tidy_diff.sh', 'negative control: no canonical tools'
        if old is not None:
            os.environ['F16_READY_TOOLS'] = old
        # Red evidence is per ticket (W4-R8: ticket 30's --red on slot B overwrote 36's shared red.json).
        g('checkout', '-q', '-f', '-B', 'f16/06', base)
        g('clean', '-q', '-fd', '-e', 'build')
        (repo / 'tests/test_a.cpp').write_text('CHECK(a == 1);\nCHECK(b == 2);\nCHECK(c == 3);\n')
        g('commit', '-q', '-am', f'06: red test\n\n{CO_AUTHOR}')
        red_sha = g('rev-parse', 'HEAD').strip()
        (repo / 'src/a.cpp').write_text('int a;\n// lane begin\nint b2;\n// lane end\nint c;\n')
        g('commit', '-q', '-am', f'06: code\n\n{CO_AUTHOR}')
        stray = g('commit-tree', f'{base}^{{tree}}', '-m', 'stray').strip()
        cpu = {**brief, 'red': {'kind': 'cpu', 'tests': ['t06']}}
        records = repo / 'build/f16-ready'
        for old_record in records.glob('red*.json'):
            old_record.unlink()

        def record(name, ticket, sha, failing):
            (records / name).write_text(json.dumps({'ticket': ticket, 'sha': sha, 'failing': failing}) + '\n')
        red_cases = [('no record', None),
                     ('legacy per-slot red.json', ('red.json', '06', red_sha, ['t06'])),
                     ("another ticket's record", ('red-07.json', '07', red_sha, ['t06'])),
                     ('record labelled with another ticket', ('red-06.json', '07', red_sha, ['t06'])),
                     ('record not at an ancestor', ('red-06.json', '06', stray, ['t06'])),
                     ('record without the brief tests', ('red-06.json', '06', red_sha, ['t05']))]
        for name, rec in red_cases:
            if rec:
                record(*rec)
            assert run_ready(repo, '06', cpu, skip_build=True) == 1, f'negative control accepted: red evidence, {name}'
        record('red-06.json', '06', red_sha, ['t06'])
        assert run_ready(repo, '06', cpu, skip_build=True) == 0, 'per-ticket red evidence must be green'
        # A --red run of another ticket on the same slot writes its own record and leaves this one alone.
        kept = red_record(repo, '06').read_text()
        g('checkout', '-q', '-f', '-B', 'f16/07', base)
        assert run_ready(repo, '07', cpu, red=True, skip_build=True) == 1, '--red without builds records no failing test'
        assert json.loads(red_record(repo, '07').read_text())['ticket'] == '07', 'the --red run labels its record'
        assert red_record(repo, '06').read_text() == kept, "negative control accepted: --red of 07 rewrote 06's evidence"
        cases.update({f'red: {name}': None for name, _ in red_cases})
    print(f'f16_ticket_ready: valid change green; {len(cases) + 10} negative controls red; canonical tools from phase')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ticket', nargs='?')
    parser.add_argument('--repo', default='.')
    parser.add_argument('--red', action='store_true', help='record the failing tests at this commit (build/f16-ready/red-<id>.json)')
    parser.add_argument('--canonical', action='store_true', help='run the phase/f16 copy of this script and its tools')
    parser.add_argument('--skip-build', action='store_true', help='scope, weakening and hygiene only (fast)')
    parser.add_argument('--phase', default='f16', metavar='NAME', help='the phase: branch NAME/<id>, folders .scratch/NAME and build/NAME-ready')
    parser.add_argument('--phase-ref', default=None, help='the phase branch the canonical tools and the brief are read from (default phase/NAME)')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.ticket:
        parser.error('ticket id required')
    repo = Path(args.repo).resolve()
    phase_ref = args.phase_ref or f'phase/{args.phase}'
    if args.canonical and not os.environ.get('F16_READY_CANONICAL'):
        temp = Path(tempfile.mkdtemp(prefix='f16-ready-'))
        for name in ('f16_ticket_ready.py', 'f16_brief.py'):
            text = subprocess.run(['git', '-C', str(repo), 'show', f'{phase_ref}:tools/{name}'], capture_output=True, text=True, check=True).stdout
            (temp / name).write_text(text)
        tools = materialize_tools(repo, phase_ref, temp / 'phase')
        env = {**os.environ, 'F16_READY_CANONICAL': '1', 'F16_READY_TOOLS': str(tools)}
        argv = [sys.executable, '-I', str(temp / 'f16_ticket_ready.py'), args.ticket, '--repo', str(repo), '--phase', args.phase]
        argv += ['--red'] * args.red + ['--skip-build'] * args.skip_build
        code = subprocess.run(argv, env=env).returncode
        shutil.rmtree(temp, ignore_errors=True)
        return code
    brief = f16_brief.read_from_phase(args.ticket, str(repo), phase_ref, phase=args.phase)
    return run_ready(repo, args.ticket, brief, red=args.red, skip_build=args.skip_build, phase=args.phase)


if __name__ == '__main__':
    sys.exit(main())
