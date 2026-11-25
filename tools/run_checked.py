#!/usr/bin/env python3
"""Run one renderer process, preserving raw status, signal, EXIT marker and log.

A PASS line never overrides a failing process. No retries or concurrent GPU runs.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shutil
import signal as signal_module
import subprocess
import sys
import tempfile
import time


def scrub_allowed_error_lines(text, allowed_error_lines=()):
    """Remove only full-line matches from error scanning; keep raw logs intact.

    Patterns are opt-in Python-call-site policy, never a generic CLI ignore.
    Newlines remain so line numbers stay comparable with the original log.
    Every removed line and the exact permitting pattern are returned as evidence.
    """
    patterns = [re.compile(pattern) for pattern in allowed_error_lines]
    scrubbed, matches = [], []
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        body = line.rstrip('\r\n')
        matched = next((pattern for pattern in patterns if pattern.fullmatch(body)), None)
        if matched is None:
            scrubbed.append(line)
        else:
            scrubbed.append(line[len(body):])
            matches.append({'line': number, 'pattern': matched.pattern, 'text': body})
    return ''.join(scrubbed), matches

RECORD_SCHEMA = 'f16-run-record/1'
ENV_PREFIXES = ('MTL_', 'PHOSPHOR_', 'F16_')
ENV_NAMES = ('ASAN_OPTIONS', 'UBSAN_OPTIONS', 'ASAN_SYMBOLIZER_PATH')
# Program used for the hang sample; tests replace it with a stub.  None = look up `sample`.
SAMPLE_PROGRAM = None
SAMPLE_TIMEOUT_SECONDS = 15
_FINGERPRINT = None


def _capture(argv, timeout=10):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return done.stdout.strip() if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _metalfx_version():
    base = Path('/System/Library/Frameworks/MetalFX.framework')
    for rel in ('Resources/version.plist', 'Resources/Info.plist', 'Versions/A/Resources/version.plist',
                'Versions/A/Resources/Info.plist'):
        path = base/rel
        if not path.is_file():
            continue
        try:
            import plistlib
            data = plistlib.loads(path.read_bytes())
        except Exception:
            continue
        for key in ('CFBundleVersion', 'CFBundleShortVersionString'):
            if data.get(key):
                return str(data[key])
    return None


def environment_fingerprint(refresh=False):
    """The facts whose change makes a pixel or timing difference environmental, not a code regression."""
    global _FINGERPRINT
    if _FINGERPRINT is None or refresh:
        metal = _capture(['xcrun', 'metal', '--version'])
        _FINGERPRINT = {'macos_version': platform.mac_ver()[0] or _capture(['sw_vers', '-productVersion']),
                        'macos_build': _capture(['sw_vers', '-buildVersion']),
                        'metal_compiler': metal.splitlines()[0] if metal else None,
                        'metalfx_version': _metalfx_version(),
                        'cpu': _capture(['sysctl', '-n', 'machdep.cpu.brand_string'])}
    return dict(_FINGERPRINT)


def environment_delta(env):
    env = os.environ if env is None else env
    return {k: v for k, v in sorted(env.items()) if k.startswith(ENV_PREFIXES) or k in ENV_NAMES}


def _run_sample(pid, destination):
    """Sample a hung child for 3 s into `destination`; bounded; returns True when a file was written."""
    program = SAMPLE_PROGRAM or shutil.which('sample')
    if not program:
        return False
    try:
        subprocess.run([program, str(pid), '3', '-file', str(destination)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=SAMPLE_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError):
        pass
    return Path(destination).is_file()


def _kill_child(process):
    """Kill exactly the child we started (it leads its own session/process group), never by name."""
    try:
        os.killpg(process.pid, signal_module.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            process.kill()
        except OSError:
            pass
    process.wait()


def run_checked(command, log, expected=0, required=(), timeout=120, marker=True, env=None, allowed_error_lines=(),
                record_dir=None):
    allowed_error_lines = tuple(allowed_error_lines)
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    record_dir = Path(record_dir) if record_dir else None
    if record_dir:
        record_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for argument in command:
        path = Path(argument)
        try:
            binary = path.name == 'phosphor' and path.is_file()
        except OSError:  # an argument that is no path at all (an inline script longer than a file name may be: ENAMETOOLONG)
            binary = False
        if binary:
            for item in (path, path.parent/'shaders/phosphor.metallib'):
                if item.is_file(): artifacts[str(item)] = hashlib.sha256(item.read_bytes()).hexdigest()
            break
    commit = subprocess.run(['git','rev-parse','HEAD'], capture_output=True, text=True).stdout.strip()
    patch = subprocess.run(['git','diff','--binary','HEAD'], capture_output=True).stdout
    untracked = subprocess.run(['git','ls-files','--others','--exclude-standard','-z'],capture_output=True).stdout
    untracked_sources = {name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                         for name in untracked.decode().split('\0') if name and Path(name).is_file()}
    begin = time.monotonic()
    timed_out = False
    sampled = False
    with log.open('wb') as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
            timed_out = True
            if record_dir:
                sampled = _run_sample(process.pid, record_dir/'sample.txt')
            _kill_child(process)
    ended = datetime.now(timezone.utc).isoformat()
    text = log.read_text(errors='replace')
    error_text, allowed_matches = scrub_allowed_error_lines(text, allowed_error_lines)
    markers = re.findall(r'^EXIT (\d+)$', text, re.M)
    end_marker = int(markers[-1]) if markers else None
    reasons = []
    if timed_out:
        reasons.append('process timeout')
    if code != expected:
        reasons.append(f'process exit {code}, expected {expected}')
    if marker and end_marker != expected:
        reasons.append(f'EXIT marker {end_marker}, expected {expected}')
    for expression in required:
        if re.search(expression, text, re.M) is None:
            reasons.append(f'missing required output: {expression}')
    if expected == 0 and re.search(r'failed assertion|\[ERROR\]|\| FAIL\b|GPU timeout|command buffers failed|Shader Validation Error|Metal Validation Error|\berror:', error_text):
        reasons.append('error/validation failure in log')
    for name, checksum in artifacts.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != checksum:
            reasons.append('artifact changed during run: ' + name)
    binary_hash = next((v for k,v in artifacts.items() if Path(k).name == 'phosphor'),None)
    status = {'command': command, 'started_utc': started, 'elapsed_seconds': time.monotonic()-begin,
              'returncode': code, 'signal': -code if code is not None and code < 0 else None,
              'exit_marker': end_marker, 'expected_exit': expected, 'timed_out': timed_out,
              'binary_sha256': binary_hash, 'artifacts': artifacts, 'commit': commit,
              'tracked_patch_sha256': hashlib.sha256(patch).hexdigest(), 'macos': platform.mac_ver()[0],
              'untracked_sources': untracked_sources,
              'allowed_error_lines': list(allowed_error_lines), 'allowed_error_matches': allowed_matches,
              'validation_env': {k:(env or os.environ).get(k) for k in ('MTL_DEBUG_LAYER','MTL_SHADER_VALIDATION','MTL_DEBUG_LAYER_WARNING_MODE')},
              'passed': not reasons, 'failures': reasons}
    log.with_suffix(log.suffix+'.status.json').write_text(json.dumps(status, indent=2)+'\n')
    if record_dir:
        write_record(record_dir, status, log, ended, env, sampled)
    return status


def write_record(record_dir, status, log, ended, env, sampled):
    record_dir = Path(record_dir)
    if Path(log).resolve() != (record_dir/'log.txt').resolve():
        shutil.copyfile(log, record_dir/'log.txt')
    environ = os.environ if env is None else env
    holder = environ.get('F16_HEAVY_LOCK_HOLDER')
    acquired = environ.get('F16_HEAVY_LOCK_ACQUIRED_UTC')
    collected = sorted(p.name for p in record_dir.iterdir()
                       if p.is_file() and p.name not in ('record.json', 'log.txt') and p.suffix in ('.json', '.txt'))
    if sampled and 'sample.txt' not in collected:
        collected.append('sample.txt')
    record = {'schema': RECORD_SCHEMA, 'command': status['command'], 'cwd': os.getcwd(),
              'env_delta': environment_delta(env), 'started_utc': status['started_utc'], 'ended_utc': ended,
              'elapsed_seconds': status['elapsed_seconds'], 'returncode': status['returncode'],
              'signal': status['signal'], 'exit_marker': status['exit_marker'],
              'expected_exit': status['expected_exit'], 'timed_out': status['timed_out'], 'commit': status['commit'],
              'tracked_patch_sha256': status['tracked_patch_sha256'], 'artifacts': status['artifacts'],
              'binary_sha256': status['binary_sha256'], 'fingerprint': environment_fingerprint(),
              'lock': ({'holder': holder, 'acquired_utc': acquired} if holder or acquired else None),
              'quiet_tag': environ.get('F16_QUIET_TAG'), 'log_path': str(log), 'log_copy': str(record_dir/'log.txt'),
              'passed': status['passed'], 'failures': status['failures'], 'collected': collected}
    (record_dir/'record.json').write_text(json.dumps(record, indent=2)+'\n')
    return record


def record_cases(folder):
    global SAMPLE_PROGRAM
    keys = {'schema', 'command', 'cwd', 'env_delta', 'started_utc', 'ended_utc', 'elapsed_seconds', 'returncode',
            'signal', 'exit_marker', 'expected_exit', 'timed_out', 'commit', 'tracked_patch_sha256', 'artifacts',
            'binary_sha256', 'fingerprint', 'lock', 'quiet_tag', 'passed', 'failures', 'collected'}
    # Start from an environment without any variable env_delta records, so the exact comparison below holds when the
    # self-test itself runs under the heavy lock, the canonical ready script (F16_READY_CANONICAL) or a sanitizer setup.
    recorded = ('MTL_', 'PHOSPHOR_', 'F16_', 'ASAN_', 'UBSAN_')
    env = {k: v for k, v in os.environ.items() if not k.startswith(recorded)}
    env.update(F16_QUIET_TAG='selftest', MTL_FAKE_FOR_TEST='1')
    rec = folder/'rec-ok'
    result = run_checked([sys.executable, '-c', "print('EXIT 0')"], folder/'rec-ok.log', record_dir=rec, env=env)
    record = json.loads((rec/'record.json').read_text())
    assert result['passed'] and keys <= set(record), keys - set(record)
    assert record['schema'] == RECORD_SCHEMA and record['timed_out'] is False and record['lock'] is None
    assert record['quiet_tag'] == 'selftest' and record['env_delta'] == {'F16_QUIET_TAG': 'selftest', 'MTL_FAKE_FOR_TEST': '1'}
    assert (rec/'log.txt').read_text() == 'EXIT 0\n'
    assert set(record['fingerprint']) == {'macos_version', 'macos_build', 'metal_compiler', 'metalfx_version', 'cpu'}
    # Timeout: the sample step runs on the live child (stub), then that child is killed.
    stub = folder/'sample_stub.sh'
    stub.write_text('#!/bin/sh\nkill -0 "$1" || exit 1\necho "stub sample of $1" > "$4"\n')
    stub.chmod(0o755)
    saved, SAMPLE_PROGRAM = SAMPLE_PROGRAM, str(stub)
    try:
        hang = folder/'rec-hang'
        result = run_checked([sys.executable, '-c', 'import time; time.sleep(60)'], folder/'rec-hang.log',
                             timeout=0.5, record_dir=hang, env=env)
    finally:
        SAMPLE_PROGRAM = saved
    record = json.loads((hang/'record.json').read_text())
    assert not result['passed'] and record['timed_out'] is True and record['returncode'] is None, record
    assert record['signal'] is None and 'sample.txt' in record['collected'], record
    assert (hang/'sample.txt').read_text().startswith('stub sample of ')
    # No record dir: no sample, no record, timeout still reported.
    saved, SAMPLE_PROGRAM = SAMPLE_PROGRAM, str(folder/'does-not-exist')
    try:
        result = run_checked([sys.executable, '-c', 'import time; time.sleep(60)'], folder/'nr.log', timeout=0.3)
    finally:
        SAMPLE_PROGRAM = saved
    assert result['timed_out'] and not result['passed']
    # A child killed by a signal is recorded with the signal number.
    sig = folder/'rec-sig'
    run_checked([sys.executable, '-c', 'import os,signal; os.kill(os.getpid(), signal.SIGABRT)'], folder/'sig.log',
                record_dir=sig, env=env)
    assert json.loads((sig/'record.json').read_text())['signal'] == 6


def self_test():
    cases = [("print('EXIT 0')", 0, True),
             ("print('PASS\\nEXIT 0'); raise SystemExit(1)", 0, False),
             ("print('PASS')", 0, False),
             ("print('FAIL\\nEXIT 1'); raise SystemExit(1)", 1, True)]
    with tempfile.TemporaryDirectory() as folder:
        for i, (source, expected, passed) in enumerate(cases):
            result = run_checked([sys.executable, '-c', source], Path(folder)/f'{i}.log', expected)
            assert result['passed'] == passed, result
        permitted = '[INFO] expected error: cache miss'
        pattern = r'\[INFO\] expected error: cache miss'
        sources = [(permitted, (), False), (permitted, (pattern,), True),
                   (permitted+'\n[ERROR] compiler failed', (pattern,), False),
                   (permitted+' Shader Validation Error', (pattern,), False),
                   (permitted+' [ERROR] compiler failed', (pattern,), False)]
        for i, (line, patterns, passed) in enumerate(sources, len(cases)):
            log = Path(folder)/f'{i}.log'
            result = run_checked([sys.executable, '-c', f'print({line!r}); print("EXIT 0")'], log,
                                 allowed_error_lines=patterns)
            assert result['passed'] == passed, result
            assert log.read_text().startswith(line), 'raw evidence was modified'
            if passed:
                assert result['allowed_error_matches'] == [{'line': 1, 'pattern': pattern, 'text': permitted}]
        record_cases(Path(folder))
        # An argument longer than a file name may be (a gate's inline zsh script) is not a path: the run must not crash on it.
        long_script = "print('EXIT 0')  # " + 'x' * 400
        result = run_checked([sys.executable, '-c', long_script], Path(folder)/'long.log', 0, record_dir=Path(folder)/'long')
        assert result['passed'], result
    print('run_checked: positive, full-line exception, false-PASS, record and long-argument controls passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--log', type=Path)
    parser.add_argument('--expect-exit', type=int, default=0)
    parser.add_argument('--require', action='append', default=[])
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--no-exit-marker', action='store_true')
    parser.add_argument('--record', type=Path, help='write record.json and log.txt into this directory')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if args.log is None and args.record is not None:
        args.log = args.record/'log.txt'
    if not command or args.log is None:
        parser.error('--log and a command after -- are required')
    result = run_checked(command, args.log, args.expect_exit, args.require, args.timeout, not args.no_exit_marker,
                         record_dir=args.record)
    print(('PASS' if result['passed'] else 'FAIL') + ': ' + str(args.log))
    if result['failures']:
        print('\n'.join(result['failures']), file=sys.stderr)
    raise SystemExit(not result['passed'])


if __name__ == '__main__':
    main()
