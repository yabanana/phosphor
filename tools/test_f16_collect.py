#!/usr/bin/env python3
"""Unit tests of tools/f16_collect.py (no GPU, no network, no system log)."""
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_collect as C  # noqa: E402

FIXTURES = HERE/'testdata'/'triage'
RECORD = {'cwd': '/repo', 'started_utc': '2026-11-19T10:00:00+00:00', 'ended_utc': '2026-11-19T10:00:05+00:00',
          'signal': None, 'returncode': 1}


def allowlist_sync_errors(allowlist_path, script_path):
    """Differences between the allowlist file and the alternatives of the grep -Ev pattern in visual_check.sh."""
    line = next(l for l in Path(script_path).read_text().splitlines() if 'messages=$(grep -Ev' in l)
    pattern = re.search(r"grep -Ev '([^']*)'", line).group(1)
    alternatives = re.split(r'(?<!\\)\|', pattern)
    listed = [l for l in Path(allowlist_path).read_text().splitlines() if l]
    errors = []
    if alternatives != listed:
        errors = [f'script has {len(alternatives)} alternatives, file {len(listed)}']
        errors += [f'only in script: {a}' for a in alternatives if a not in listed]
        errors += [f'only in file: {a}' for a in listed if a not in alternatives]
    return errors


class RunDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def log(self, text, **record):
        (self.dir/'log.txt').write_text(text)
        return dict(RECORD, **record)


class AllowlistTest(unittest.TestCase):
    def test_in_sync_with_visual_check(self):
        self.assertEqual(allowlist_sync_errors(C.ALLOWLIST_FILE, HERE/'visual_check.sh'), [])

    def test_negative_control_corrupted_allowlist_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = C.ALLOWLIST_FILE.read_text().splitlines()
            for corrupt in (lines[1:], lines+['^extra'], [lines[0]+'x']+lines[1:]):
                path = Path(folder)/'a.txt'
                path.write_text('\n'.join(corrupt)+'\n')
                self.assertTrue(allowlist_sync_errors(path, HERE/'visual_check.sh'))

    def test_allowlist_matches_known_lines(self):
        patterns = C.load_allowlist()
        self.assertTrue(any(p.search('[INFO] hello') for p in patterns))
        self.assertTrue(any(p.search('RT checks 3 failures 0 | PASS') for p in patterns))
        # decal-attached-orphan*: the rejection is the rig's expected outcome (rerun of 22.1 on 7041e71f, 2026-12-17)
        orphan = ('[WARN] [2026-12-17 05:47:27] /r/src/renderer/decal_scene.cpp:93: decal entity 5 rejected: the attached '
                  'instance was destroyed or its id recycled (incarnation mismatch)')
        self.assertTrue(any(p.search(orphan) for p in patterns))
        self.assertFalse(any(p.search(orphan.replace('decal entity 5 rejected', 'decal entity 5 dropped')) for p in patterns))
        # decal-attached-orphan-reuse: the reusing quad's new mesh opens a bucket (SceneStore::createBucket): structure growth
        grown = '[WARN] [t] /r/src/platform/metal/gpu_scene_buffers.cpp:339: GPU scene buffers reallocated during the frame loop: full re-upload'
        self.assertTrue(any(p.search(grown) for p in patterns))
        self.assertFalse(any(p.search(grown + ' (again)') for p in patterns))
        partial = ('[WARN] [t] /r/src/app/engine.cpp:900: Per-pass GPU statistics hold 20 of 80 measured frames: compiling the '
                   'frame graph restarts them')
        self.assertTrue(any(p.search(partial) for p in patterns))
        self.assertFalse(any(p.search(partial + ' (again)') for p in patterns))
        self.assertFalse(any(p.search('GPU feedback failure: x') for p in patterns))


class DiagnosticsTest(RunDirCase):
    def test_first_error_with_context_and_filter(self):
        src = self.dir/'foo.cpp'
        src.write_text('\n'.join(f'line {n}' for n in range(1, 21))+'\n')
        text = f'{src}:10:3: error: bad\n{src}:15:1: warning: meh\n/other/x.cpp:2:2: error: old\n'
        record = self.log(text, cwd=str(self.dir))
        result = C.collect_diagnostics(self.dir, record)
        self.assertEqual(result['error_count'], 2)
        first = result['first_error']
        self.assertEqual((first['file'], first['line']), (str(src), 10))
        self.assertEqual([c['line'] for c in first['context']], list(range(7, 14)))
        self.assertTrue((self.dir/'diagnostics.json').is_file())
        # keep only locations inside added lines
        filtered = C.collect_diagnostics(self.dir, record, {str(src): [[14, 16]]})
        self.assertEqual(filtered['error_count'], 0)
        self.assertEqual(len(filtered['warnings']), 1)
        self.assertIsNone(filtered['first_error'])
        self.assertIsNone(C.collect_diagnostics(self.dir, record, {str(src): [[1, 2]]}))

    def test_clean_log_gives_none(self):
        self.assertIsNone(C.collect_diagnostics(self.dir, self.log('all fine\n')))


class TestsCollectorTest(RunDirCase):
    def test_failed_and_skipped(self):
        shutil.copy(FIXTURES/'test-failure'/'junit.xml', self.dir/'junit.xml')
        result = C.collect_tests(self.dir, RECORD, required_tests=['skipped case', 'passing case', 'absent'])
        self.assertEqual(result['failed_count'], 1)
        failure = result['failed'][0]
        self.assertEqual((failure['name'], failure['file'], failure['line']),
                         ('terrain fixture', '/repo/tests/test_x.cpp', 152))
        self.assertEqual(result['skipped'], ['skipped case'])
        self.assertEqual({(r['name'], r['reason']) for r in result['required_not_executed']},
                         {('skipped case', 'skipped'), ('absent', 'not listed')})

    def test_no_xml_gives_none_and_mutation_removes_failure(self):
        self.assertIsNone(C.collect_tests(self.dir, RECORD))
        text = (FIXTURES/'test-failure'/'junit.xml').read_text()
        text = re.sub(r'<failure.*?</failure>', '', text, flags=re.S)
        (self.dir/'junit.xml').write_text(text)
        self.assertEqual(C.collect_tests(self.dir, RECORD)['failed_count'], 0)


class SanitizerTest(RunDirCase):
    def test_asan_project_frame_and_stacks(self):
        shutil.copy(FIXTURES/'sanitizer'/'asan.4242', self.dir/'asan.4242')
        result = C.collect_sanitizer(self.dir, self.log('x\n'))
        self.assertEqual(result['kind'], 'heap-use-after-free')
        self.assertEqual(result['first_project_frame']['file'], 'tests/test_x.cpp')
        self.assertEqual(result['first_project_frame']['line'], 152)
        self.assertEqual(result['free_stack_first_project_frame']['function'], 'release()')
        self.assertEqual(result['alloc_stack_first_project_frame']['line'], 60)
        self.assertFalse(result['third_party_only'])

    def test_third_party_frame_and_ubsan_in_log(self):
        text = ('/repo/build/_deps/mikktspace-src/mikktspace.c:1667:5: runtime error: shift exponent 32 is too large\n'
                '    #0 0x1 in genTangSpace /repo/build/_deps/mikktspace-src/mikktspace.c:1667:5\n')
        result = C.collect_sanitizer(self.dir, self.log(text))
        self.assertEqual(result['tool'], 'UndefinedBehaviorSanitizer')
        self.assertTrue(result['third_party_only'])
        project = '/repo/src/core/x.cpp:7:1: runtime error: signed integer overflow\n'
        result = C.collect_sanitizer(self.dir, self.log(project))
        self.assertEqual(result['first_project_frame']['file'], 'src/core/x.cpp')

    def test_clean_gives_none(self):
        self.assertIsNone(C.collect_sanitizer(self.dir, self.log('nothing\n')))


class CrashTest(RunDirCase):
    def setUp(self):
        super().setUp()
        self.reports = self.dir/'reports'
        shutil.copytree(FIXTURES/'crash'/'reports', self.reports)

    def test_matches_by_time_window_and_name(self):
        result = C.collect_crash(self.dir, RECORD, self.reports, ['phosphor'])
        self.assertTrue(result['file'].endswith('phosphor-2026-11-19-100003.ips'))
        self.assertEqual(result['exception_type'], 'EXC_BAD_ACCESS')
        self.assertEqual(result['top_frames'][0]['symbol'], 'encodeScene')
        self.assertEqual(result['top_frames'][0]['image'], 'phosphor')
        self.assertEqual(result['first_project_frame']['symbol'], 'encodeScene')
        self.assertEqual(result['other_matches'], 0)
        self.assertTrue((self.dir/'crash.json').is_file())

    def test_file_outside_window_is_ignored(self):
        late = dict(RECORD, started_utc='2026-11-19T11:00:00+00:00', ended_utc='2026-11-19T11:00:05+00:00')
        early = dict(RECORD, started_utc='2026-11-19T09:00:00+00:00', ended_utc='2026-11-19T09:00:05+00:00')
        for record in (late, early):
            self.assertIsNone(C.collect_crash(self.dir, record, self.reports, ['phosphor']))
        self.assertFalse((self.dir/'crash.json').exists())

    def test_other_process_names_ignored(self):
        self.assertIsNone(C.collect_crash(self.dir, RECORD, self.reports, ['soc_bench']))
        self.assertEqual(C.collect_crash(self.dir, RECORD, self.reports, ['Safari'])['procName'], 'Safari')

    def test_missing_directory(self):
        self.assertIsNone(C.collect_crash(self.dir, RECORD, self.dir/'none', ['phosphor']))


class KilledHangTest(RunDirCase):
    def test_killed_only_without_crash(self):
        record = dict(RECORD, signal=9)
        self.assertEqual(C.collect_killed(self.dir, record)['signal_name'], 'SIGKILL')
        (self.dir/'crash.json').write_text('{}')
        self.assertIsNone(C.collect_killed(self.dir, record))
        self.assertIsNone(C.collect_killed(self.dir, RECORD))

    def test_hang_top_stack(self):
        self.assertIsNone(C.collect_hang(self.dir, RECORD))
        shutil.copy(FIXTURES/'hang'/'sample.txt', self.dir/'sample.txt')
        result = C.collect_hang(self.dir, RECORD)
        self.assertEqual(result['top_stacks'][0]['symbol'], '__psynch_cvwait')
        self.assertEqual(result['top_stacks'][0]['image'], 'libsystem_kernel.dylib')


class MetalTest(RunDirCase):
    def test_feedback_and_validation(self):
        text = ('[INFO] frame 1\nEXIT 0\n'
                'GPU feedback failure: Error Domain=MTLCommandBufferErrorDomain Code=1 "timeout"\n'
                'Metal Validation Error: bad buffer in pass "Instance cull"\n')
        result = C.collect_metal(self.dir, self.log(text))
        self.assertEqual(result['unmatched_count'], 2)
        self.assertEqual(result['gpu_feedback_failures'][0]['domain'], 'MTLCommandBufferErrorDomain')
        self.assertEqual(result['gpu_feedback_failures'][0]['code'], 1)
        self.assertEqual(result['validation'][0]['labels'], ['Instance cull'])

    def test_shader_validation_line_from_stderr(self):
        # Real line of B0 spike D2 (MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1).
        line = ("Invalid Metal usage: Invalid store in 'device' or 'constant' address space at offset 256, executing compute "
                'function: "d2_oob"  MTLBuffer: <no label>, length:256,  gpuAddress: 0x310000')
        result = C.collect_metal(self.dir, self.log('[INFO] x\n' + line + '\nEXIT 0\n'))
        entry = result['validation'][0]
        self.assertEqual((entry['kind'], entry['stage'], entry['function'], entry['offset'], entry['buffer_length']),
                         ('shader-validation', 'compute', 'd2_oob', 256, 256))

    def test_overflow_skip_fail_line_is_flagged(self):
        # F16 R7 (second closing review, item 5): the PIPELINES line with the verdict is allowlisted (^PIPELINES), so a FAIL riding on it
        # alone passes the collector (the control); the separate OVERFLOW-SKIP FAIL line does not.
        pipelines = ('PIPELINES requests 10 | archive hits 9 misses 1 | fallback draws 0 | overflow-skip visibility misses 0 holds 1 neutral 0 '
                     'fallbacks 0 (measured 0 1 0 0), shadows misses 0 holds 0 neutral 0 fallbacks 0 (measured 0 0 0 0), direct misses 0 '
                     'holds 0 neutral 0 fallbacks 0 (measured 0 0 0 0), measured misses 0 holds 1 neutral 0 fallbacks 0 | overflow-skip FAIL')
        fail = 'OVERFLOW-SKIP FAIL owner=visibility misses=0 holds=1 fallbacks=0'
        self.assertIsNone(C.collect_metal(self.dir, self.log('[INFO] x\n' + pipelines + '\nEXIT 0\n')))  # control: the verdict alone is missed
        result = C.collect_metal(self.dir, self.log('[INFO] x\n' + pipelines + '\n' + fail + '\nEXIT 0\n'))
        self.assertEqual(result['unmatched_count'], 1)
        self.assertEqual(result['unmatched_sample'], [fail])
        self.assertFalse(any(p.search(fail) for p in C.load_allowlist()))

    def test_overflow_skip_hold_abandoned_line_is_flagged(self):
        # F16 R7 (third closing review, item 5): a twin that can never become final releases the gate's hold and prints this line once;
        # the collector must not let it pass (control: the same log without it is clean).
        line = 'OVERFLOW-SKIP HOLD-ABANDONED owner=visibility form=Visibility_overflow_fallback_(overflow_skip):bits=1 reason=failed'
        self.assertIsNone(C.collect_metal(self.dir, self.log('[INFO] x\nBENCH 1\nEXIT 0\n')))
        result = C.collect_metal(self.dir, self.log('[INFO] x\nBENCH 1\n' + line + '\nEXIT 0\n'))
        self.assertEqual(result['unmatched_count'], 1)
        self.assertEqual(result['unmatched_sample'], [line])
        self.assertFalse(any(p.search(line) for p in C.load_allowlist()))

    def test_r7_informational_lines_pass_and_r7_verdict_lines_do_not(self):
        # F16 R7 regression (HARV, ras-volume-toggle@deferral RED on 6ced72eb): the R7 lines in the formats src/app/engine_f16_oit.cpp
        # finishF16Oit and src/app/engine.cpp print.  Informational by design, printed without any debug flag (allowlisted, like
        # TRANSPARENCY-GATE / TRANSPARENCY-ACTIVATION): the routed holds' counters and a run-time lobe guide activation.
        informational = ('TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0',
                         'TRANSPARENCY-ROUTE-HOLD edits 12 | placements 3 | held-last 1',
                         'LOBE-GUIDE-ALLOCATION frame 41 | cause activation | allocations 812-815 | bytes 33177600 | measured 0',
                         'LOBE-GUIDE-ALLOCATION frame 200 | cause activation | allocations 9-9 | bytes 1024 | measured 1')
        for line in informational:
            self.assertIsNone(C.collect_metal(self.dir, self.log('[INFO] x\nBENCH 1\n' + line + '\nEXIT 0\n')), line)
        # Verdict, anomaly or debug-flag lines (R7 rigs and --debug-* only) stay unexpected messages; so does anything riding on an
        # allowlisted prefix (the patterns are anchored at both ends).
        flagged = ('TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0 | FAIL',
                   'TRANSPARENCY-ROUTE-HOLD edits x | placements 0 | held-last 0',
                   'LOBE-GUIDE-ALLOCATION frame 41 | cause growth | allocations 812-815 | bytes 33177600 | measured 0',
                   'LOBE-GUIDE-ALLOCATION frame 41 | cause activation | allocations 812-815 | bytes 33177600 | measured 2',
                   'ROUTE-HOLD FAIL thick add-frame 20 still held at frame 60 (bound 40 frames)',
                   'ROUTE-HOLD thick add-frame 20 applied-frame 22 held-observed 2',
                   'ROUTE-LATE FAIL add-frame 20 still held at frame 60 (bound 40 frames)',
                   'ROUTE-LATE add-frame 20 applied-frame 22 unroute-frame 23 held-observed 2',
                   'PIPELINE-DELAY frames 3 | delayed 12 | pending 0 | abandoned-twins 0',
                   'BLEND-GATE-LAG frames 40 | lagged 40 | split 40',
                   'ACTIVATION RIG TIMEOUT key=activation-toggle held=1 frame=599 (the run ended)')
        for line in flagged:
            result = C.collect_metal(self.dir, self.log('[INFO] x\nBENCH 1\n' + line + '\nEXIT 0\n'))
            self.assertEqual(result and result['unmatched_sample'], [line], line)

    def test_allowlisted_log_is_clean_and_nonzero_exit_is_not(self):
        self.assertIsNone(C.collect_metal(self.dir, self.log('[INFO] x\nBENCH 1\nEXIT 0\n')))
        self.assertEqual(C.collect_metal(self.dir, self.log('[INFO] x\nEXIT 3\n'))['unmatched_count'], 1)


class ReportImagesPassthroughTest(RunDirCase):
    def test_report_fields_tolerate_absence(self):
        path = self.dir/'r.json'
        path.write_text(json.dumps({'gpu_allocations': 2, 'pipelines': {'measured': {'fallbackDraws': 5}}}))
        result = C.collect_report(self.dir, RECORD, path)
        self.assertEqual((result['gpu_allocations'], result['fallbackDraws']), (2, 5))
        self.assertIsNone(result['archiveMisses'])
        self.assertIsNone(result['overflow_frames'])
        self.assertIsNone(result['transparency'])
        self.assertIsNone(C.collect_report(self.dir, RECORD, self.dir/'missing.json'))

    def test_report_nested_fallback_lookup(self):
        path = self.dir/'r.json'
        path.write_text(json.dumps({'gpu_allocations': 0, 'pipelines': {'stats': {'archiveMisses': 4}},
                                    'meshlets': {'overflow_frames': 1}, 'transparency': {'a': 1}}))
        result = C.collect_report(self.dir, RECORD, path)
        self.assertEqual((result['archiveMisses'], result['overflow_frames'], result['transparency']), (4, 1, {'a': 1}))

    def test_images(self):
        path = self.dir/'d.txt'
        path.write_text('152 of 2073600 pixels differ (tolerance 0), max delta 31, PSNR inf dB\n')
        result = C.collect_images(self.dir, RECORD, path)
        self.assertEqual((result['differing'], result['total'], result['max_delta']), (152, 2073600, 31))
        self.assertIsNone(result['psnr_db'])
        path.write_text('size mismatch: 10x10 vs 20x20\n')
        self.assertTrue(C.collect_images(self.dir, RECORD, path)['size_mismatch'])
        path.write_text('garbage')
        self.assertIsNone(C.collect_images(self.dir, RECORD, path))

    def test_gate_and_timing_passthrough(self):
        path = self.dir/'g.json'
        path.write_text('{"passed": false, "name": "x"}')
        self.assertEqual(C.collect_gate(self.dir, RECORD, path), {'passed': False, 'name': 'x'})
        self.assertEqual(json.loads((self.dir/'gate.json').read_text())['name'], 'x')
        path.write_text('{"disturbed": true, "busy_seen": false}')
        self.assertTrue(C.collect_timing(self.dir, RECORD, path)['disturbed'])
        self.assertIsNone(C.collect_timing(self.dir, RECORD, None))


class SystemTest(RunDirCase):
    class Done:
        returncode = 0
        stdout = ('{"timestamp": "t1", "eventMessage": "GPU Restart: channel 3", "processImagePath": "/kernel"}\n'
                  '{"timestamp": "t2", "eventMessage": "jetsam killed pid 1", "processImagePath": "/x/launchd"}\n'
                  'not json\n')

    def test_stub_runner_and_skip(self):
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return self.Done()
        result = C.collect_system(self.dir, RECORD, runner=runner, skip=False)
        self.assertEqual(len(result['gpu_reset_events']), 1)
        self.assertEqual(len(result['memory_events']), 1)
        self.assertEqual(calls[0][:2], ['log', 'show'])
        self.assertIn('ndjson', calls[0])
        calls.clear()
        self.assertIsNone(C.collect_system(self.dir, RECORD, runner=runner, skip=True))
        self.assertEqual(calls, [])


TRACKED = ['src/renderer/material_extension_pack.h', 'src/renderer/scene_store.cpp', 'tests/test_terrain_fixture.cpp',
           'tests/test_worker_pool.cpp']


class RealArtifactsTest(RunDirCase):
    """Shapes of real macOS artifacts: atos basenames in ASan, doctest junit, .ips with basename sourceFile."""

    def real_record(self, name):
        return json.loads((FIXTURES/name/'record.json').read_text())

    def test_real_asan_basenames_resolve_through_tracked_files(self):
        shutil.copy(FIXTURES/'real-sanitizer'/'log.txt', self.dir/'log.txt')
        record = self.real_record('real-sanitizer')
        result = C.collect_sanitizer(self.dir, record, TRACKED)
        self.assertEqual(result['kind'], 'heap-use-after-free')
        first = result['first_project_frame']
        self.assertEqual((first['file'], first['line'], first['resolved_from_basename']),
                         ('src/renderer/material_extension_pack.h', 55, True))
        # libc++ headers are not project files; the operator new/delete overrides never lead alloc/free stacks
        self.assertEqual(result['free_stack_first_project_frame']['file'], 'src/renderer/scene_store.cpp')
        self.assertEqual(result['alloc_stack_first_project_frame']['file'], 'src/renderer/scene_store.cpp')
        self.assertEqual(result['alloc_stack_first_project_frame']['line'], 48)
        self.assertFalse(result['third_party_only'])

    def test_negative_control_without_tracked_files_nothing_resolves(self):
        shutil.copy(FIXTURES/'real-sanitizer'/'log.txt', self.dir/'log.txt')
        result = C.collect_sanitizer(self.dir, self.real_record('real-sanitizer'), [])
        self.assertIsNone(result['first_project_frame'])
        self.assertTrue(result['third_party_only'])

    def test_ambiguous_basename_is_listed_not_guessed(self):
        shutil.copy(FIXTURES/'real-sanitizer'/'log.txt', self.dir/'log.txt')
        tracked = TRACKED + ['src/other/material_extension_pack.h']
        result = C.collect_sanitizer(self.dir, self.real_record('real-sanitizer'), tracked)
        self.assertEqual(result['ambiguous_basenames']['material_extension_pack.h'],
                         ['src/other/material_extension_pack.h', 'src/renderer/material_extension_pack.h'])
        # never a guess: the ambiguous frame is skipped and the next resolvable one (the test) leads
        self.assertEqual(result['first_project_frame']['file'], 'tests/test_terrain_fixture.cpp')

    def test_real_junit_shape(self):
        shutil.copy(FIXTURES/'real-junit-pass'/'junit.xml', self.dir/'junit.xml')
        result = C.collect_tests(self.dir, RECORD, required_tests=['aliasing: empty graph gives an empty plan', 'nope'])
        self.assertEqual(result['assertions'], 2359029)
        self.assertEqual(result['failed_count'], 0)
        self.assertEqual(result['executed'], result['cases'])  # doctest never writes skipped cases
        self.assertEqual(result['skipped'], [])
        self.assertEqual([r['name'] for r in result['required_not_executed']], ['nope'])

    def test_real_junit_failure_shape(self):
        shutil.copy(FIXTURES/'real-junit-fail'/'junit.xml', self.dir/'junit.xml')
        result = C.collect_tests(self.dir, RECORD)
        failure = result['failed'][0]
        self.assertEqual((failure['file'].rsplit('/', 1)[-1], failure['line'], failure['message']),
                         ('test_terrain_fixture.cpp', 153, '1 == 2'))

    def test_paren_location_form(self):
        (self.dir/'junit.xml').write_text('<testsuites><testsuite tests="1"><testcase name="c"><failure message="m" '
                                          'type="CHECK">a.cpp(12):\nCHECK( x ) is NOT correct!</failure></testcase>'
                                          '</testsuite></testsuites>')
        failure = C.collect_tests(self.dir, RECORD)['failed'][0]
        self.assertEqual((failure['file'], failure['line']), ('a.cpp', 12))

    def test_real_crash_reports(self):
        reports = FIXTURES/'real-crash'/'reports'
        record = self.real_record('real-crash')
        result = C.collect_crash(self.dir, record, reports, ['phosphor_tests'], TRACKED)
        self.assertTrue(result['file'].endswith('113216.ips'))
        self.assertEqual(result['other_matches'], 0)  # the 2026-11-19 report is outside the window
        self.assertEqual((result['exception_type'], result['signal']), ('EXC_CRASH', 'SIGABRT'))
        self.assertEqual(result['top_frames'][0]['symbol'], '__pthread_kill')
        first = result['first_project_frame']
        self.assertEqual((first['source_file'], first['source_line'], first['resolved_from_basename']),
                         ('src/renderer/material_extension_pack.h', 55, True))
        # nothing resolves (empty listing): a project frame by symbol only, without a file
        old = dict(record, started_utc='2026-11-19T14:36:30+00:00', ended_utc='2026-11-19T14:36:35+00:00')
        result = C.collect_crash(self.dir, old, reports, ['phosphor_tests'], [])
        self.assertTrue(result['file'].endswith('153634.ips'))
        first = result['first_project_frame']
        self.assertEqual((first['symbol'][:29], first['source_file'], first['from_symbol']),
                         ('phosphor::materialFeatureBits', None, True))


    def test_real_spike_crash_symbol_only(self):
        # Real .ips of B0 spike D3 (assert-mode abort): no sourceFile anywhere; the project frame is the spike's own
        # function (soc::…) in the process's binary, not only phosphor::/doctest symbols.
        reports = HERE/'testdata'/'crash-reports'
        record = dict(RECORD, started_utc='2026-11-20T11:24:19+00:00', ended_utc='2026-11-20T11:24:22+00:00')
        result = C.collect_crash(self.dir, record, reports, ['f16_spike'], [])
        self.assertIsNotNone(result)
        first = result['first_project_frame']
        self.assertTrue(first['symbol'].startswith('soc::'), first)
        self.assertTrue(first['from_symbol'])
        self.assertIn('MTL4DebugComputeCommandEncoder dispatchThreads', ' '.join(f['symbol'] or '' for f in result['top_frames']))


class RunAllTest(RunDirCase):
    def test_run_all_updates_collected(self):
        shutil.copy(FIXTURES/'test-failure'/'junit.xml', self.dir/'junit.xml')
        (self.dir/'log.txt').write_text('x\n')
        (self.dir/'record.json').write_text(json.dumps(dict(RECORD, collected=[])))
        written = C.run_all(self.dir, only=['tests'])
        self.assertEqual(written, ['tests.json'])
        self.assertEqual(json.loads((self.dir/'record.json').read_text())['collected'], ['tests.json'])


if __name__ == '__main__':
    unittest.main()
