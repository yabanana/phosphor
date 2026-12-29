#!/usr/bin/env python3
"""F9 Release check: Compiler lookupArchives must not hide a changed alpha function.

Run explicitly on the Mac:
  mise exec -- python3 tools/rt_archive_reload_check.py \
      --build build/release --out build/f9-validation/archive-reload

The build must already contain the app, its AOT archive, probe AIR files and
hot-reload-probe.metallib. This script never builds/changes those artifacts.
It runs the normal probe, then compiles only a poisoned temporary rt_intersections.metal
against an unchanged copy of rt_common.h and links a new probe library in the new output
directory. --debug-hot-reload works in Release without the Debug-only watcher.
No --pipeline-sync: that diagnostic disables PipelineCache::reload itself.

Archive hit counts are direct Archive API results. compilerCalls counts public
Compiler API calls; lookupArchives does not expose whether its hint hit.

Exit status: 0 PASS, 1 FAIL, 2 wrong arguments or missing inputs, 3 INCOMPLETE: a run
ended before three frames had the new library, and nothing else is wrong with it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import gpu_lock
from run_checked import run_checked, scrub_allowed_error_lines


VALIDATION_ERROR = re.compile(
    r'failed assertion|\[ERROR\]|GPU timeout|command buffers failed|Shader Validation Error|'
    r'Metal Validation Error|\berror:')
CHECK = re.compile(r'^RT check frame (\d+).*?opaque-alpha (\d+).*?\| (PASS|FAIL)(?:$|:)', re.M)
SUMMARY = r'^RT checks [1-9][0-9]* failures \d+ \| (PASS|FAIL) \|'
RELOAD = re.compile(r'Shaders reloaded: generation')
ACTIVE = r'^HOT-RELOAD .*\| PASS$'
OLD_SCENE = re.compile(r'HOT-RELOAD reloads 1 \| probe pixels 0 \| other pixels \d+ in 4\+ colours \| FAIL')
# A ray check that fails only because of the altered alpha function.
ALTERED_ALPHA = re.compile(r'^RT check frame .* failures 0 opaque-alpha ([1-9]\d*) invalid-mesh 0 \| FAIL$', re.M)


def forward_probe_archive_miss(repo: Path) -> str:
    # Observed normal consequence of changing forward_fs to the probe. Exact
    # producer, pipeline names, function, hash fields and line ending only;
    # an actual compiler/validation error adjacent to or appended here remains.
    location = re.escape(str(repo/'src/platform/metal/pipeline_cache.cpp'))
    digest = r'[0-9A-Fa-f]{64}'
    return (r'\[INFO\] \[[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\] '
            + location + r':[0-9]+: Pipeline archive miss: Forward (?:generic|v0) '
            + r'\(Failed with error: Failed to find fragment function forward_fs with key:Key:   ' + digest
            + r' Function hash  ' + digest + r' air-nt   ' + digest + r' air-nt plugin  ' + digest + r' metal framework\)')


ALLOWED_ERROR_LINES = (forward_probe_archive_miss(Path(__file__).resolve().parents[1]),)


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_cache(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith(('#', '//')):
            continue
        match = re.match(r'([^:=]+):[^=]+=(.*)$', line)
        if match:
            result[match[1]] = match[2]
    return result


def shader_modules(table: str) -> dict[str, list[str]]:
    """{module: its compiler flags} in link order, from build/generated/shader_modules.inc: rows `{"name", {"flag", ...}},`."""
    rows = [re.findall(r'"([^"]*)"', line) for line in table.splitlines()]
    return {name: flags for name, *flags in rows}


def ordered_probe_air(probe_dir: Path, replacement: Path, modules: dict[str, list[str]]) -> list[Path]:
    # The table, not the files on disk: AIR of a source that is no module any more can remain there.
    if 'rt_intersections' not in modules:
        raise ValueError('the shader module table lacks the RT module')
    missing = [name for name in modules if not (probe_dir/f'{name}.air').is_file()]
    if missing:
        raise ValueError('probe AIR files are incomplete; build phosphor_probe_shaders first: '+str(missing))
    return [replacement if name == 'rt_intersections' else probe_dir/f'{name}.air' for name in modules]


def poison_alpha(source: str) -> str:
    needle = '    ++payload.alphaTests;'
    if needle not in source:
        raise ValueError('no alpha function counts its tests any more')
    return source.replace(needle, needle + '\n    ++payload.opaqueAlphaTests; // F9 archive-hint reload negative control')


def archive_environment() -> dict[str, str]:
    env = dict(os.environ)
    # Release has no automatic API-validation define. Explicit zeros also
    # prevent an inherited validation setting from disabling the AOT archive.
    for key in list(env):
        if key.startswith('MTL_SHADER_VALIDATION') or key in {
            'MTL_DEBUG_LAYER', 'MTL_DEBUG_LAYER_WARNING_MODE', 'MTL_CAPTURE_ENABLED', 'METAL_DEVICE_WRAPPER_TYPE'}:
            env.pop(key)
    env['MTL_DEBUG_LAYER'] = '0'
    env['MTL_SHADER_VALIDATION'] = '0'
    return env


def assess(text: str, report: dict, negative: bool, allowed_error_lines=ALLOWED_ERROR_LINES) -> list[str]:
    errors = []
    error_text, allowed_matches = scrub_allowed_error_lines(text, allowed_error_lines)
    if VALIDATION_ERROR.search(error_text):
        errors.append('unexpected GPU, compiler, or validation error')
    if 'Validation Enabled' in text:
        errors.append('Metal validation was enabled; this is not the archive-active path')
    reloads = list(RELOAD.finditer(text))
    if len(reloads) != 1:
        errors.append('expected exactly one applied shader generation')
    checks = list(CHECK.finditer(text))
    if reloads:
        before = [check for check in checks if check.start() < reloads[0].start()]
        after = [check for check in checks if check.start() > reloads[0].end()]
        if not before or any(check[3] != 'PASS' for check in before):
            errors.append('missing clean RT checks before reload')
        if negative:
            slots = {int(check[1]) % 3 for check in after if check[3] == 'FAIL' and int(check[2]) > 0}
            if slots != {0, 1, 2}:
                errors.append('changed alpha function was not observed on every IFT slot')
        else:
            slots = {int(check[1]) % 3 for check in after if check[3] == 'PASS'}
            if slots != {0, 1, 2} or any(check[3] != 'PASS' for check in checks):
                errors.append('RT checks did not remain correct on all slots after reload')
    if re.search(ACTIVE, text, re.M) is None:
        errors.append('probe capture does not prove the new raster library became active')
    pipelines = report.get('pipelines', {})
    for field in ('archiveHits', 'archiveMisses', 'compilerCalls'):
        value = pipelines.get(field)
        if type(value) is not int or value <= 0:
            errors.append(f'pipelines.{field} must be positive')
    for field, expected in (('reloads', 1), ('reloadFailures', 0), ('failures', 0), ('renderThreadCompiles', 0)):
        if pipelines.get(field) != expected:
            errors.append(f'pipelines.{field} must equal {expected}')
    if pipelines.get('archiveMisses', 0) < len(allowed_matches):
        errors.append('reported archive misses do not cover the permitted log lines')
    rt = report.get('rt', {})
    if rt.get('enabled') is not True or rt.get('checks', 0) <= 0 or rt.get('alpha_tests', 0) <= 0:
        errors.append('missing enabled, checked RT work with real MASK intersections')
    if negative:
        if rt.get('check_failures', 0) <= 0 or rt.get('opaque_alpha_tests', 0) <= 0:
            errors.append('report did not confirm the intentional alpha counter violation')
    elif rt.get('check_failures') != 0 or rt.get('opaque_alpha_tests') != 0:
        errors.append('normal probe produced RT checker failures')
    return errors


def incomplete_reason(text: str, report: dict, negative: bool, errors: list[str]) -> str | None:
    """Why a run answers nothing, if its only problem is that one or two frames followed the new library: each IFT slot needs one."""
    after = re.findall(r'^RT check frame .*', text.partition(RELOAD.pattern)[2], re.M)
    if not 0 < len(after) < 3:
        return None
    checks = len(re.findall(r'^RT check frame ', text, re.M))
    altered = [int(tests) for tests in ALTERED_ALPHA.findall(text)]
    rt = report.get('rt', {})
    if (report.get('frames'), rt.get('check_failures'), rt.get('opaque_alpha_tests')) != (checks, len(altered), sum(altered)):
        return None  # a frame without a check, or a failed check that the altered function does not explain
    failed = re.findall(r'^.*\| FAIL\b.*', text, re.M)
    reason = f'frames after the new library: {len(after)}, needed: 3; repeat with more --frames'
    expected = {'changed alpha function was not observed on every IFT slot' if negative else
                'RT checks did not remain correct on all slots after reload'}
    if len(after) == 1 and len(failed) == 1 and OLD_SCENE.fullmatch(failed[0]):
        # Engine::frame waits for a library that is still pending in the captured last frame, but after it chose the raster pipeline.
        expected |= {'missing required output: ' + ACTIVE, 'probe capture does not prove the new raster library became active'}
        if negative:
            expected.add('report did not confirm the intentional alpha counter violation')
        else:
            expected |= {'process exit 1, expected 0', 'EXIT marker 1, expected 0', 'error/validation failure in log'}
        reason += ('. The captured last frame shows the old raster library, probably because the new one was applied while that frame '
                   'was prepared; a longer run tells this from a reload that never reaches the raster pipeline: ' + failed[0])
    elif negative and not len(altered) == len(after) == len(failed) - 1:
        return None  # only these frames and the summary of the ray checks may fail
    return reason if set(errors) == expected else None


def assert_unchanged(files: dict[str, str]) -> None:
    for name, expected in files.items():
        path = Path(name)
        if not path.is_file() or checksum(path) != expected:
            raise RuntimeError('input/source/build artifact changed during check: ' + name)


def compile_step(command: list[str], log: Path, timeout: float, env: dict[str, str]) -> dict:
    started = time.monotonic()
    timed_out = False
    with log.open('wb') as output:
        try:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, env=env)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = None
            timed_out = True
    status = {'command': command, 'returncode': code, 'timed_out': timed_out,
              'elapsed_seconds': time.monotonic()-started, 'passed': code == 0 and not timed_out}
    log.with_suffix(log.suffix+'.status.json').write_text(json.dumps(status, indent=2)+'\n')
    if not status['passed']:
        raise RuntimeError(f'poison compilation/link failed; see {log}')
    return status


def run_case(name: str, command: list[str], out: Path, env: dict[str, str], immutable: dict[str, str],
             timeout: float, negative: bool) -> dict:
    log = out / f'{name}.log'
    report_path = out / f'{name}.json'
    command = [*command, '--report', str(report_path), '--capture', str(out / f'{name}.png')]
    with gpu_lock.hold():
        status = run_checked(command, log, expected=int(negative), timeout=timeout, env=env,
                             required=(ACTIVE, SUMMARY),
                             allowed_error_lines=ALLOWED_ERROR_LINES)
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    text = log.read_text(errors='replace')
    errors = list(status['failures']) + assess(text, report, negative)
    assert_unchanged(immutable)
    result = {'name': name, 'passed': not errors, 'failures': errors,
              'expected_exit': int(negative), 'status': str(log)+'.status.json',
              'report': str(report_path), 'pipelines': report.get('pipelines'), 'rt': report.get('rt')}
    if reason := incomplete_reason(text, report, negative, errors):
        result['incomplete'] = reason
        print(f'INCOMPLETE: {name}: {reason}', flush=True)
    else:
        print(('PASS' if result['passed'] else 'FAIL') + ': ' + name, flush=True)
    return result


def self_test() -> None:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        probe = root / 'probe'; probe.mkdir()
        for name in ('a.air', 'material_passes.air', 'rt_intersections.air', 'rt_scene.air', 'z.air'):
            (probe/name).write_bytes(b'test')
        replacement = root / 'poison.air'
        modules = shader_modules('{"material_passes", {"-std=metal4.0", }},\n{"a", {"-std=metal4.0", }},\n'
                                 '{"rt_intersections", {"-std=metal4.0", "-I", "/source with spaces/src", }},\n{"z", {}},\n')
        assert modules['rt_intersections'] == ['-std=metal4.0', '-I', '/source with spaces/src']
        linked = ordered_probe_air(probe, replacement, modules)  # rt_scene.air on disk is no module
        assert linked == [probe/'material_passes.air', probe/'a.air', replacement, probe/'z.air']
        shader = (Path(__file__).resolve().parents[1]/'shaders/rt_intersections.metal').read_text()
        functions = re.split(r'\[\[intersection\(', poison_alpha(shader))[1:]
        assert functions and all('    ++payload.opaqueAlphaTests; //' in body for body in functions)
        report = {'pipelines': {'archiveHits': 25, 'archiveMisses': 2, 'compilerCalls': 2, 'reloads': 1, 'reloadFailures': 0,
                                'failures': 0, 'renderThreadCompiles': 0},
                  'rt': {'enabled': True, 'checks': 4, 'alpha_tests': 12, 'check_failures': 0, 'opaque_alpha_tests': 0}}
        assert re.search(SUMMARY, 'RT checks 4 failures 4 | FAIL | edge-excluded rays 0 of 2048') and not re.search(SUMMARY, 'RT checks 0 failures 0 | FAIL | edge')
        before = 'RT check frame 0 | checked 512 | opaque-alpha 0 invalid-mesh 0 | PASS\n'
        reload = 'Shaders reloaded: generation 2\n'
        after = ''.join(f'RT check frame {i} | checked 512 | opaque-alpha 0 invalid-mesh 0 | PASS\n' for i in (6, 7, 8))
        tail = 'HOT-RELOAD reloads 1 | probe pixels 100 | PASS\n'
        assert not assess(before+reload+after+tail, report, False)
        source_root = Path(__file__).resolve().parents[1]
        h = 'A'*64
        miss = (f'[INFO] [2026-10-07 15:39:27] {source_root}/src/platform/metal/pipeline_cache.cpp:449: '
                f'Pipeline archive miss: Forward generic (Failed with error: Failed to find fragment function forward_fs '
                f'with key:Key:   {h} Function hash  {h} air-nt   {h} air-nt plugin  {h} metal framework)')
        clean, matches = scrub_allowed_error_lines(miss+'\n', ALLOWED_ERROR_LINES)
        assert clean == '\n' and len(matches) == 1
        assert not assess(before+miss+'\n'+reload+after+tail, report, False)
        for extra in (' [ERROR] compiler failed', ' Shader Validation Error', '\n[ERROR] compiler failed', '\nerror: bad shader'):
            assert assess(before+miss+extra+'\n'+reload+after+tail, report, False)
        for bad in (miss.replace('forward_fs', 'rt_trace_rays'), miss.replace('[INFO]', '[ERROR]'),
                    miss.replace('Forward generic', 'Forward v99'), miss.replace(h, 'A'*63, 1)):
            assert assess(before+bad+'\n'+reload+after+tail, report, False)
        poison = after.replace('opaque-alpha 0', 'opaque-alpha 3').replace('| PASS', '| FAIL')
        report['rt']['check_failures'] = 3; report['rt']['opaque_alpha_tests'] = 9
        valid = before+reload+poison+tail
        assert not assess(valid, report, True)
        assert assess(before+reload+after+tail, report, True)  # Stale IFT never sees poison.
        assert assess(valid+'Shader Validation Error\n', report, True)
        assert assess(valid+'Metal GPU Validation Enabled\n', report, True)
        report['pipelines']['archiveHits'] = 0
        assert assess(valid, report, True)
    print('rt_archive_reload_check: CPU controls passed; no compiler or GPU run')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build', type=Path, default=Path('build/release'))
    parser.add_argument('--out', type=Path)
    # An uncached library compiles for about 1 s: 180 frames can end before three of them have drawn with it.
    parser.add_argument('--frames', type=int, default=1500)
    parser.add_argument('--frame-delay-ms', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=240)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.out is None:
        parser.error('--out is required and must not exist')
    if args.frames < 120 or not 1 <= args.frame_delay_ms <= 1000:
        parser.error('at least 120 frames and a delay in 1..1000 ms are required for asynchronous reload')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    repo = Path(__file__).resolve().parents[1]
    build, out = args.build.resolve(), args.out.resolve()
    cache_path = build/'CMakeCache.txt'
    cache = read_cache(cache_path)
    if cache.get('CMAKE_BUILD_TYPE') != 'Release':
        parser.error('this archive-active test requires a configured Release build')
    if Path(cache.get('CMAKE_HOME_DIRECTORY', '')).resolve() != repo:
        parser.error('build CMAKE_HOME_DIRECTORY does not match this source checkout')
    if out.exists():
        parser.error('--out already exists; old evidence must not be overwritten')
    table_path = build/'generated/shader_modules.inc'
    modules = shader_modules(table_path.read_text())
    flags = modules['rt_intersections']
    app = build/'phosphor'
    library = build/'shaders/phosphor.metallib'
    archive = build/'shaders/phosphor-archive.metallib'
    normal_probe = build/'shaders/hot-reload-probe.metallib'
    scene = repo/'assets/sponza/Sponza.gltf'
    generated = build/'generated'
    original_scene = repo/'shaders/rt_intersections.metal'
    original_common = repo/'shaders/rt_common.h'
    poison_air, poison_library = out/'rt_intersections-poison.air', out/'poison.metallib'
    linked_air = ordered_probe_air(build/'shaders/probe', poison_air, modules)
    inputs = [app, library, archive, normal_probe, scene, cache_path, table_path,
              original_scene, original_common, repo/'src/renderer/gpu_types.h',
              *sorted((build/'shaders/probe').glob('*.air')), *sorted(generated.rglob('*.h'))]
    for path in inputs:
        if not path.is_file():
            parser.error('missing required input: '+str(path))
    if not os.access(app, os.X_OK):
        parser.error('renderer is not executable: '+str(app))
    if not generated.is_dir():
        parser.error('generated include directory missing: '+str(generated))
    # Hash relevant shader inputs too: compilation must not race an edit in
    # another task, and this runner never rewrites originals or build outputs.
    inputs.extend(sorted((repo/'shaders').glob('*.h')))
    inputs.extend(sorted((repo/'shaders').glob('*.metal')))
    immutable = {str(path): checksum(path) for path in inputs}
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(repo)
    environment = archive_environment()
    common = [str(app), '--offscreen', '--no-ui', '--no-vsync', '--fixed-timestep', '--bench', '4', '--scene', str(scene),
              '--rt', 'on', '--rt-probe', 'primary', '--debug-rt', '1', '--frames-in-flight', '3', '--warmup', '0',
              '--frames', str(args.frames), '--resolution', '640x360', '--debug-frame-delay-ms', str(args.frame_delay_ms),
              '--pipeline-archive', str(archive)]
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'F9 archive-hint IFT hot reload',
                'build': str(build), 'build_type': cache['CMAKE_BUILD_TYPE'], 'metal_flags': flags, 'linked_probe_modules': list(modules),
                'immutable_inputs': immutable, 'state': 'RUNNING', 'results': [], 'compile_steps': []}
    manifest_path = out/'summary.json'
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    def finish(state: str) -> int:
        manifest['state'] = state
        save()
        return {'PASS': 0, 'FAIL': 1, 'INCOMPLETE': 3}[state]
    save()
    try:
        positive = run_case('positive', [*common, '--debug-hot-reload', str(normal_probe)], out, environment,
                            immutable, args.timeout, False)
        manifest['results'].append(positive)
        save()
        if 'incomplete' in positive:
            return finish('INCOMPLETE')
        if not positive['passed']:
            raise RuntimeError('normal archive-active reload failed; poison run not started')
        with tempfile.TemporaryDirectory(prefix='poison-source-', dir=out) as temporary:
            temporary = Path(temporary)
            shader = temporary/'rt_intersections.metal'
            header = temporary/'rt_common.h'
            shader.write_text(poison_alpha(original_scene.read_text()))
            shutil.copyfile(original_common, header)
            # Keep the exact changed source as evidence after the temporary
            # compile directory is removed. The normal shader remains intact.
            shutil.copyfile(shader, out/'poison-rt_intersections.metal')
            compile_command = ['xcrun', '-sdk', 'macosx', 'metal', *flags, '-I', str(repo/'shaders'), '-DPHOSPHOR_HOT_RELOAD_PROBE=1',
                               '-c', str(shader), '-o', str(poison_air)]
            link_command = ['xcrun', '-sdk', 'macosx', 'metallib', *map(str, linked_air), '-o', str(poison_library)]
            for name, command in (('compile', compile_command), ('link', link_command)):
                manifest['compile_steps'].append(compile_step(command, out/f'{name}.log', args.timeout, environment))
                save()
        assert_unchanged(immutable)
        generated_hashes = {str(path): checksum(path) for path in (poison_air, poison_library, out/'poison-rt_intersections.metal')}
        manifest['generated_artifacts'] = generated_hashes
        negative = run_case('alpha-poison', [*common, '--debug-hot-reload', str(poison_library)], out, environment,
                            {**immutable, **generated_hashes}, args.timeout, True)
        manifest['results'].append(negative)
        if 'incomplete' in negative:
            return finish('INCOMPLETE')
        return finish('PASS' if negative['passed'] else 'FAIL')
    except Exception as error:
        manifest['error'] = str(error)
        print('FAIL: '+str(error), file=sys.stderr)
        return finish('FAIL')


if __name__ == '__main__':
    raise SystemExit(main())
