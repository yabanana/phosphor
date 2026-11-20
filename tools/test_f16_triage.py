#!/usr/bin/env python3
"""Unit tests of tools/f16_triage.py against the synthetic run directories in tools/testdata/triage (no GPU)."""
import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_collect as C  # noqa: E402
import f16_triage as T  # noqa: E402

FIXTURES = HERE/'testdata'/'triage'
SPEC_CLASSES = ['build-error', 'lint', 'test-failure', 'sanitizer', 'crash', 'nondeterministic', 'hang', 'killed',
                'gpu-fault', 'metal-validation', 'pixel-diff', 'gpu-reset', 'gate-miss', 'non-discriminating',
                'report-field', 'timing-void', 'lock-busy', 'no-quiet-window', 'environment-changed', 'base-red',
                'merge-conflict', 'writer-blocked', 'writer-failed-ready', 'writer-incomplete', 'writer-violation',
                'unclassified']


def run_fixture(source, workdir, mutate=None, table=None):
    """Copy a fixture, run its collectors, triage; returns (result, expected, run dir)."""
    run_dir = Path(tempfile.mkdtemp(dir=workdir))/source.name
    shutil.copytree(source, run_dir)
    expected = json.loads((run_dir/'expected.json').read_text())
    if mutate:
        mutate(run_dir, expected)
    options = json.loads((run_dir/'collect.json').read_text()) if (run_dir/'collect.json').is_file() else {}
    rel = lambda key: run_dir/options[key] if key in options else None
    tracked_file = run_dir/'tracked.txt'
    tracked = tracked_file.read_text().split() if tracked_file.is_file() else None
    # never scan the real ~/Library/Logs/DiagnosticReports: fixtures without reports get an empty directory
    C.run_all(run_dir, tracked=tracked, reports_dir=rel('reports_dir') or Path(workdir)/'no-reports', procs=options.get('procs'), report=rel('report'),
              image_diff=rel('image_diff'), gate=rel('gate'), timing=rel('timing'))
    result = T.triage(run_dir, table, manifest=rel_path(run_dir, expected, 'fingerprint_manifest'),
                      base_ready=rel_path(run_dir, expected, 'base_ready'),
                      rerun=rel_path(run_dir, expected, 'rerun'))
    return result, expected, run_dir


def rel_path(run_dir, expected, key):
    return run_dir/expected[key] if key in expected else None


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def triage_fixture(self, name, mutate=None, table=None):
        return run_fixture(FIXTURES/name, self.work, mutate, table)


class ClassFixturesTest(FixtureCase):
    def test_every_spec_class_has_a_fixture(self):
        names = {p.name for p in FIXTURES.iterdir() if p.is_dir()}
        for cls in SPEC_CLASSES:
            self.assertTrue(cls in names or (cls == 'unclassified' and '_unseen' in names), cls)
        table_classes = {r['class'] for r in T.json.loads(T.TABLE_FILE.read_text())['rules']}
        self.assertEqual(table_classes - {'pass'}, set(SPEC_CLASSES) - {'unclassified'})

    def test_every_fixture_gives_its_expected_verdict(self):
        fixtures = sorted(p for p in FIXTURES.iterdir() if p.is_dir())
        self.assertGreaterEqual(len(fixtures), 31)
        for source in fixtures:
            with self.subTest(fixture=source.name):
                result, expected, run_dir = self.triage_fixture(source.name)
                self.assertEqual(result['class'], expected['class'])
                self.assertEqual(result['owner'], expected['owner'])
                if 'signature_contains' in expected:
                    self.assertIn(expected['signature_contains'], result['signature'])
                if 'location' in expected:
                    self.assertEqual([result['location']['file'], result['location']['line']], expected['location'])
                for key in ('class', 'owner', 'ticket', 'signature', 'evidence', 'next_steps'):
                    self.assertIn(key, result)
                self.assertEqual(json.loads((run_dir/'triage.json').read_text())['class'], expected['class'])
                for path in result['evidence']:
                    self.assertTrue(Path(path).exists(), path)

    def test_unseen_signature_is_unclassified(self):
        result, _, _ = self.triage_fixture('_unseen')
        self.assertEqual(result['class'], 'unclassified')
        self.assertIn('STOP', result['next_steps'][0])
        # the same record with a rule that matches it is no longer unclassified: the table decides, not the code
        table = json.loads(T.TABLE_FILE.read_text())
        table['rules'].insert(0, {'class': 'lock-busy', 'owner': 'automatic', 'evidence': [], 'next_steps': [],
                                  'signature': 'x', 'when': [{'src': 'record', 'op': 'eq', 'path': 'returncode',
                                                              'value': 7}]})
        self.assertEqual(self.triage_fixture('_unseen', table=table)[0]['class'], 'lock-busy')


class MutationControlsTest(FixtureCase):
    def test_removing_the_junit_failure_changes_the_class(self):
        def strip(run_dir, expected):
            text = (run_dir/'junit.xml').read_text()
            (run_dir/'junit.xml').write_text(re.sub(r'<failure.*?</failure>', '', text, flags=re.S))
        self.assertEqual(self.triage_fixture('test-failure', strip)[0]['class'], 'unclassified')

    def test_removing_the_rerun_loses_nondeterministic(self):
        result = self.triage_fixture('nondeterministic', lambda d, e: e.pop('rerun'))[0]
        self.assertEqual(result['class'], 'unclassified')

    def test_a_failing_rerun_is_not_nondeterministic(self):
        def failing(run_dir, expected):
            record = json.loads((run_dir/'rerun'/'record.json').read_text())
            record['passed'] = False
            (run_dir/'rerun'/'record.json').write_text(json.dumps(record))
        self.assertNotEqual(self.triage_fixture('nondeterministic', failing)[0]['class'], 'nondeterministic')

    def test_matching_fingerprint_removes_environment_changed(self):
        def same(run_dir, expected):
            manifest = json.loads((run_dir/'manifest.json').read_text())
            record = json.loads((run_dir/'record.json').read_text())
            record['fingerprint'] = manifest['fingerprint']
            (run_dir/'record.json').write_text(json.dumps(record))
        self.assertNotEqual(self.triage_fixture('environment-changed', same)[0]['class'], 'environment-changed')

    def test_environment_changed_wins_over_everything(self):
        def with_failure(run_dir, expected):
            shutil.copy(FIXTURES/'test-failure'/'junit.xml', run_dir/'junit.xml')
        self.assertEqual(self.triage_fixture('environment-changed', with_failure)[0]['class'], 'environment-changed')

    def test_base_red_requires_every_failure_in_the_list(self):
        self.assertEqual(self.triage_fixture('base-red', lambda d, e: (d/'base-ready.txt').write_text('other\n'))[0]
                         ['class'], 'test-failure')

    def test_crash_without_project_frame_goes_to_opus(self):
        def third_party(run_dir, expected):
            for path in (run_dir/'reports').glob('*.ips'):
                path.write_text(path.read_text().replace('"path": "/repo/build/release/phosphor"',
                                                         '"path": "/usr/lib/other"'))
        result = self.triage_fixture('crash', third_party)[0]
        self.assertEqual((result['class'], result['owner']), ('crash', 'opus'))

    def test_crash_outside_window_is_killed_not_crash(self):
        def outside(run_dir, expected):
            record = json.loads((run_dir/'record.json').read_text())
            record['started_utc'], record['ended_utc'] = '2026-11-19T12:00:00+00:00', '2026-11-19T12:00:05+00:00'
            (run_dir/'record.json').write_text(json.dumps(record))
        self.assertEqual(self.triage_fixture('crash', outside)[0]['class'], 'killed')

    def test_sanitizer_third_party_goes_to_opus(self):
        def third_party(run_dir, expected):
            path = run_dir/'asan.4242'
            path.write_text(path.read_text().replace('/repo/', '/repo/build/_deps/x-src/'))
        result = self.triage_fixture('sanitizer', third_party)[0]
        self.assertEqual((result['class'], result['owner']), ('sanitizer', 'opus'))

    def test_pass_with_a_gate_miss_is_not_a_pass(self):
        def miss(run_dir, expected):
            (run_dir/'gate_in.json').write_text('{"passed": false, "name": "g"}')
            (run_dir/'collect.json').write_text('{"gate": "gate_in.json"}')
        self.assertEqual(self.triage_fixture('pass', miss)[0]['class'], 'gate-miss')

    def test_table_order_first_match_wins(self):
        table = json.loads(T.TABLE_FILE.read_text())
        self.assertEqual(table['rules'][0]['class'], 'environment-changed')
        self.assertEqual(table['rules'][-1]['class'], 'pass')


class AttributionTest(FixtureCase):
    def test_ticket_regex(self):
        for subject, ticket in [('F16-B0: add collectors', 'F16-B0'), ('F16.07a: fix x', '07a'), ('13b0: x', '13b0'),
                                ('F16-13b: y', '13b'), ('07: z', '07'), ('Merge branch main', None),
                                ('fix typo', None), ('F16: planning', None)]:
            self.assertEqual(T.ticket_of_subject(subject), ticket, subject)

    def git(self, repo, *args):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args], cwd=repo,
                              capture_output=True, text=True, check=True).stdout

    def test_blame_maps_commit_subject_to_ticket(self):
        repo = self.work/'repo'
        (repo/'src').mkdir(parents=True)
        self.git(repo, 'init', '-q')
        (repo/'src'/'a.cpp').write_text('one\ntwo\n')
        self.git(repo, 'add', '.')
        self.git(repo, 'commit', '-q', '-m', 'F16.07a: first')
        (repo/'src'/'a.cpp').write_text('one\ntwo\nthree\n')
        self.git(repo, 'commit', '-q', '-am', 'unrelated cleanup')
        record = {'cwd': str(repo)}
        self.assertEqual(T.attribute(('src/a.cpp', 1), record), '07a')
        self.assertIsNone(T.attribute(('src/a.cpp', 3), record))
        self.assertEqual(T.attribute((str(repo/'src'/'a.cpp'), 2), record), '07a')
        (repo/'src'/'a.cpp').write_text('one\ntwo\nthree\nfour\n')
        self.assertIsNone(T.attribute(('src/a.cpp', 4), record))  # not committed yet
        self.assertIsNone(T.attribute(('src/missing.cpp', 1), record))

    def test_triage_with_attribute_sets_ticket(self):
        repo = self.work/'repo'
        (repo/'tests').mkdir(parents=True)
        self.git(repo, 'init', '-q')
        (repo/'tests'/'test_x.cpp').write_text('\n'.join('l%d' % n for n in range(200))+'\n')
        self.git(repo, 'add', '.')
        self.git(repo, 'commit', '-q', '-m', 'F16.12: tests')
        source = FIXTURES/'test-failure'
        run_dir = self.work/'run'
        shutil.copytree(source, run_dir)
        record = json.loads((run_dir/'record.json').read_text())
        record['cwd'] = str(repo)
        (run_dir/'record.json').write_text(json.dumps(record))
        junit = (run_dir/'junit.xml').read_text().replace('/repo/', str(repo)+'/')
        (run_dir/'junit.xml').write_text(junit)
        C.run_all(run_dir)
        result = T.triage(run_dir, do_attribute=True)
        self.assertEqual((result['class'], result['ticket']), ('test-failure', '12'))
        self.assertIsNone(T.triage(run_dir, do_attribute=False)['ticket'])


class CliTest(FixtureCase):
    def test_route_never_prints_the_raw_log(self):
        run_dir = self.work/'run'
        shutil.copytree(FIXTURES/'build-error', run_dir)
        C.run_all(run_dir)
        done = subprocess.run([sys.executable, '-I', str(HERE/'f16_triage.py'), str(run_dir), '--route'],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn('to: writer', done.stdout)
        self.assertIn('class: build-error', done.stdout)
        self.assertIn('diagnostics.json', done.stdout)
        self.assertNotIn('FAILED: foo.o', done.stdout)
        self.assertNotIn('Building CXX', done.stdout)

    def test_pass_exits_zero_and_missing_record_fails(self):
        run_dir = self.work/'run'
        shutil.copytree(FIXTURES/'pass', run_dir)
        done = subprocess.run([sys.executable, '-I', str(HERE/'f16_triage.py'), str(run_dir)], capture_output=True,
                              text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        done = subprocess.run([sys.executable, '-I', str(HERE/'f16_triage.py'), str(self.work/'nope')],
                              capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)


if __name__ == '__main__':
    unittest.main()
