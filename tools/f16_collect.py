#!/usr/bin/env python3
"""F16 diagnostic collectors (b0-spec section 2.2).

Each collector is `collect_<name>(run_dir, record, **options) -> dict | None` and writes `<name>.json`
into the run directory.  A collector returns None (and writes nothing) when its source is absent or holds
no finding; `tests`, `report`, `images`, `gate` and `timing` return a dict whenever their input exists
because a clean result is information there.  `record` is the parsed `record.json` of the run
(tools/run_checked.py --record).  Nobody reads a raw log: the triage (tools/f16_triage.py) reads these
files.  Stdlib only; no GPU, no network.

Order matters in one place: `killed` looks at `crash.json`, so run `crash` first (the CLI does).
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import signal as signal_module
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ALLOWLIST_FILE = HERE/'testdata'/'metal_log_allowlist.txt'
PROJECT_DIRS = ('src', 'tests', 'tools', 'bench', 'shaders')
DEFAULT_PROCS = ('phosphor', 'phosphor_tests', 'soc_bench', 'agx_link_stress')
DEFAULT_REPORTS_DIR = Path('~/Library/Logs/DiagnosticReports').expanduser()
CRASH_SLACK_SECONDS = 5  # a crash report is written shortly AFTER the process ended

COLLECTORS = ('diagnostics', 'tests', 'sanitizer', 'crash', 'killed', 'hang', 'metal', 'report', 'images', 'gate',
              'timing', 'system')


# ---------------------------------------------------------------- helpers
def log_text(run_dir, record):
    """The run's log: log.txt in the run directory, else the path the record names."""
    candidates = [Path(run_dir)/'log.txt']
    for key in ('log_copy', 'log_path'):
        if record and record.get(key):
            candidates.append(Path(record[key]))
    for path in candidates:
        if path.is_file():
            return path.read_text(errors='replace')
    return ''


def write_result(run_dir, name, data):
    (Path(run_dir)/f'{name}.json').write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
    return data


def parse_time(text):
    """Parse an ISO time or a macOS crash-report time ('2026-11-19 10:23:11.00 +0100') into aware UTC."""
    text = text.strip()
    for fmt in ('%Y-%m-%d %H:%M:%S.%f %z', '%Y-%m-%d %H:%M:%S %z'):
        try:
            return datetime.strptime(text, fmt).astimezone(timezone.utc)
        except ValueError:
            pass
    value = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def repo_root(record):
    return Path((record or {}).get('cwd') or os.getcwd())


_TRACKED_CACHE = {}


def tracked_files(record, override=None):
    """Tracked project files (git ls-files in the record's cwd), cached per cwd; `override` injects a listing."""
    if override is not None:
        return list(override)
    cwd = str(repo_root(record))
    if cwd not in _TRACKED_CACHE:
        try:
            done = subprocess.run(['git', 'ls-files', '-z', '--'] + list(PROJECT_DIRS), cwd=cwd,
                                  capture_output=True, text=True, timeout=30)
            _TRACKED_CACHE[cwd] = done.stdout.split('\0') if done.returncode == 0 else []
        except (OSError, subprocess.SubprocessError):
            _TRACKED_CACHE[cwd] = []
    return [f for f in _TRACKED_CACHE[cwd] if f]


class Resolver:
    """Maps a frame's file (full path or macOS atos basename) to a repo-relative project path.

    A basename with exactly one tracked match under the project dirs resolves (resolved_from_basename);
    zero matches is not a project file (libc++ headers); several matches stay unresolved and are listed in
    `ambiguous`, never guessed.
    """

    def __init__(self, record, tracked=None):
        self.record = record
        self.files = [f for f in tracked_files(record, tracked) if f.split('/', 1)[0] in PROJECT_DIRS]
        self.ambiguous = {}

    def resolve(self, file):
        """(repo-relative path or None, resolved_from_basename)."""
        if not file:
            return None, False
        if '/' in file:
            return project_relative(file, self.record), False
        matches = sorted(f for f in self.files if f.rsplit('/', 1)[-1] == file)
        if len(matches) == 1:
            return matches[0], True
        if len(matches) > 1:
            self.ambiguous[file] = matches
        return None, False


def project_relative(path, record):
    """Path relative to the repo root when `path` is a project file (src/ tests/ tools/ bench/), else None."""
    if not path or '/_deps/' in path:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            candidate = candidate.relative_to(repo_root(record))
        except ValueError:
            return None
    parts = candidate.parts
    if parts and parts[0] in PROJECT_DIRS:
        return str(candidate)
    return None


# ---------------------------------------------------------------- diagnostics
CLANG_RE = re.compile(r'^(?P<file>[^\s:][^:]*?):(?P<line>\d+):(?P<col>\d+): (?P<sev>error|warning): (?P<msg>.*)$')


def _in_ranges(ranges, line):
    return any(lo <= line <= hi for lo, hi in ranges)


def _added_ranges(added_lines, file, record):
    """Ranges added for `file`; keys may be repo-relative or absolute.  None = no filter for this file."""
    root = repo_root(record)
    for key, ranges in added_lines.items():
        if file == key or str(root/key) == file or file.endswith('/'+key):
            return [tuple(r) if isinstance(r, (list, tuple)) else (r, r) for r in ranges]
    return []


def _context(file, line, record, radius=3):
    path = Path(file)
    if not path.is_absolute():
        path = repo_root(record)/path
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return None
    lo, hi = max(1, line-radius), min(len(lines), line+radius)
    return [{'line': n, 'text': lines[n-1]} for n in range(lo, hi+1)]


def collect_diagnostics(run_dir, record, added_lines=None):
    items = []
    for text_line in log_text(run_dir, record).splitlines():
        m = CLANG_RE.match(text_line)
        if m:
            items.append({'file': m['file'], 'line': int(m['line']), 'col': int(m['col']),
                          'severity': m['sev'], 'message': m['msg']})
    if not items:
        return None
    filtered = added_lines is not None
    if filtered:
        items = [d for d in items if _in_ranges(_added_ranges(added_lines, d['file'], record), d['line'])]
    errors = [d for d in items if d['severity'] == 'error']
    result = {'filtered_to_added_lines': filtered, 'errors': errors,
              'warnings': [d for d in items if d['severity'] == 'warning'],
              'error_count': len(errors), 'first_error': None}
    if errors:
        first = dict(errors[0])
        first['context'] = _context(first['file'], first['line'], record)
        result['first_error'] = first
    if not items:
        return None
    return write_result(run_dir, 'diagnostics', result)


# ---------------------------------------------------------------- tests (doctest junit)
# doctest writes `file:line:` (gnu-file-line, the default off Windows) or `file(line):`
LOCATION_RE = re.compile(r'(?P<file>[^\s:<>"()]+\.(?:cpp|cc|h|hpp|py|mm|metal|c))(?::|\()(?P<line>\d+)')


def collect_tests(run_dir, record, required_tests=()):
    run_dir = Path(run_dir)
    suites = []
    for path in sorted(run_dir.glob('*.xml')):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        if root.tag in ('testsuites', 'testsuite'):
            suites.append((path.name, root))
    if not suites:
        return None
    cases, failed, skipped, executed = 0, [], [], []
    # doctest: `tests` counts ASSERTIONS, every testcase has status="run", filtered-out cases are absent.
    assertions = sum(int(ts.get('tests') or 0) for _, root in suites for ts in root.iter('testsuite')) or None
    for _, root in suites:
        for case in root.iter('testcase'):
            cases += 1
            name = case.get('name', '')
            if case.find('skipped') is not None or case.get('status') == 'skipped':
                skipped.append(name)
                continue
            executed.append(name)
            problems = [e for e in list(case.findall('failure'))+list(case.findall('error'))]
            if problems:
                first = problems[0]
                body = (first.text or '')
                body_lines = body.strip().splitlines()
                message = (first.get('message') or '').strip() or (body_lines[0] if body_lines else '')
                file, line = case.get('file'), case.get('line')
                m = LOCATION_RE.search(body) or LOCATION_RE.search(first.get('message') or '')
                if m:
                    file, line = m['file'], m['line']
                failed.append({'name': name, 'file': file, 'line': int(line) if line else None,
                               'message': message, 'detail': ' '.join(body.split())[:400]})
    missing = [t for t in required_tests if t not in executed]
    result = {'files': [n for n, _ in suites], 'cases': cases, 'assertions': assertions, 'executed': len(executed), 'failed': failed,
              'failed_count': len(failed), 'skipped': skipped, 'required_tests': list(required_tests),
              'required_not_executed': [{'name': t, 'reason': 'skipped' if t in skipped else 'not listed'}
                                        for t in missing]}
    return write_result(run_dir, 'tests', result)


# ---------------------------------------------------------------- sanitizer
ASAN_RE = re.compile(r'==\d+==ERROR: (?P<tool>AddressSanitizer|LeakSanitizer|ThreadSanitizer): (?P<kind>[\w-]+)')
UBSAN_RE = re.compile(r'^(?P<file>[^\s:][^:]*):(?P<line>\d+):(?P<col>\d+): runtime error: (?P<msg>.*)$')
FRAME_RE = re.compile(r'^\s*#(?P<n>\d+) 0x[0-9a-f]+ in (?P<func>.+?) (?P<file>/?[^\s:]+):(?P<line>\d+)(?::\d+)?\s*$')
FRAME_NOFILE_RE = re.compile(r'^\s*#(?P<n>\d+) 0x[0-9a-f]+ in (?P<func>\S+)')


ALLOCATOR_RE = re.compile(r'^(operator (new|delete)|malloc|free|calloc|realloc)\b')


def _frames(lines):
    out = []
    for text in lines:
        m = FRAME_RE.match(text)
        if m:
            out.append({'function': m['func'], 'file': m['file'], 'line': int(m['line'])})
            continue
        m = FRAME_NOFILE_RE.match(text)
        if m:
            out.append({'function': re.sub(r'\+0x[0-9a-f]+$', '', m['func']), 'file': None, 'line': None})
    return out


def _first_project(frames, resolver):
    """First frame in a project file; allocator-override frames (operator new/delete, malloc, free) are skipped."""
    for frame in frames:
        if ALLOCATOR_RE.match(frame['function']):
            continue
        rel, from_basename = resolver.resolve(frame['file'])
        if rel:
            return dict(frame, file=rel, resolved_from_basename=from_basename)
    return None


def _section(lines, header_prefixes):
    """All frames after a 'freed by ...' / 'previously allocated by ...' line, up to the next blank line."""
    for i, text in enumerate(lines):
        if any(text.startswith(h) for h in header_prefixes):
            block = []
            for follow in lines[i+1:]:
                if not follow.strip():
                    break
                block.append(follow)
            return _frames(block)
    return None


def collect_sanitizer(run_dir, record, tracked=None):
    run_dir = Path(run_dir)
    resolver = Resolver(record, tracked)
    sources = [('log.txt', log_text(run_dir, record))]
    for pattern in ('asan.*', 'ubsan.*'):
        for path in sorted(run_dir.glob(pattern)):
            if path.is_file():
                sources.append((path.name, path.read_text(errors='replace')))
    for name, text in sources:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            asan = ASAN_RE.search(line)
            ub = UBSAN_RE.match(line) if not asan else None
            if not (asan or ub):
                continue
            tail = lines[i+1:i+300]
            frames = _frames(tail)
            if asan:
                alloc = _section(tail, ('previously allocated by', 'allocated by'))
                free = _section(tail, ('freed by',))
                result = {'tool': asan['tool'], 'kind': asan['kind'], 'summary': line.strip(), 'source': name,
                          'first_frame': frames[0] if frames else None,
                          'alloc_stack': alloc[:8] if alloc else None, 'free_stack': free[:8] if free else None,
                          'location': None}
                access = _frames(tail[:next((n for n, f in enumerate(tail) if not f.strip()), len(tail))])
                result['first_project_frame'] = _first_project(access, resolver)
                result['alloc_stack_first_project_frame'] = _first_project(alloc or [], resolver)
                result['free_stack_first_project_frame'] = _first_project(free or [], resolver)
            else:
                frames = frames or []
                location = {'file': ub['file'], 'line': int(ub['line'])}
                rel, _ = resolver.resolve(ub['file'])
                result = {'tool': 'UndefinedBehaviorSanitizer', 'kind': 'runtime-error', 'summary': ub['msg'],
                          'source': name, 'first_frame': frames[0] if frames else location,
                          'alloc_stack': None, 'free_stack': None, 'location': location,
                          'first_project_frame': (dict(location, file=rel, function=None) if rel else
                                                  _first_project(frames, resolver))}
            result['ambiguous_basenames'] = resolver.ambiguous
            result['third_party_only'] = result['first_project_frame'] is None
            return write_result(run_dir, 'sanitizer', result)
    return None


# ---------------------------------------------------------------- crash (.ips)
def parse_ips(path):
    """(header, body) of a macOS .ips report: first line JSON header, rest a JSON body; None when unreadable."""
    try:
        text = Path(path).read_text(errors='replace')
        head, _, rest = text.partition('\n')
        header = json.loads(head)
        body = json.loads(rest) if rest.strip() else {}
        return header, body
    except (OSError, ValueError):
        return None


def _crash_time(header, body):
    for source, key in ((body, 'captureTime'), (header, 'timestamp')):
        if isinstance(source, dict) and source.get(key):
            try:
                return parse_time(source[key])
            except ValueError:
                continue
    return None


def collect_crash(run_dir, record, reports_dir=None, procs=None, tracked=None):
    """Match crash reports by process name and capture time inside the run window, never by pid."""
    reports_dir = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
    procs = set(procs) if procs else set(DEFAULT_PROCS)
    if not reports_dir.is_dir() or not record.get('started_utc') or not record.get('ended_utc'):
        return None
    start = parse_time(record['started_utc'])-timedelta(seconds=1)
    end = parse_time(record['ended_utc'])+timedelta(seconds=CRASH_SLACK_SECONDS)
    matches = []
    for path in sorted(reports_dir.glob('*.ips')):
        parsed = parse_ips(path)
        if not parsed:
            continue
        header, body = parsed
        name = body.get('procName') or header.get('app_name') or ''
        when = _crash_time(header, body)
        if when is None or not (start <= when <= end):
            continue
        if name not in procs and not name.endswith('_spike'):
            continue
        matches.append((when, path, name, body))
    if not matches:
        return None
    when, path, name, body = sorted(matches, key=lambda m: m[0])[0]
    resolver = Resolver(record, tracked)
    images = body.get('usedImages') or []
    threads = body.get('threads') or []
    index = body.get('faultingThread', 0)
    frames = []
    if isinstance(index, int) and 0 <= index < len(threads):
        for fr in (threads[index].get('frames') or [])[:12]:
            image = images[fr['imageIndex']] if isinstance(fr.get('imageIndex'), int) and \
                0 <= fr['imageIndex'] < len(images) and isinstance(images[fr['imageIndex']], dict) else {}
            frames.append({'symbol': fr.get('symbol'), 'image': image.get('name'), 'image_path': image.get('path'),
                           'image_offset': fr.get('imageOffset'), 'source_file': fr.get('sourceFile'),
                           'source_line': fr.get('sourceLine')})
    exception = body.get('exception') or {}
    project = None
    root = str(repo_root(record))
    for fr in frames:
        rel, from_basename = resolver.resolve(fr['source_file'])
        if rel:
            project = dict(fr, source_file=rel, resolved_from_basename=from_basename)
            break
    if project is None:
        # No source info: a frame of the process's own binary (image name == procName) in a project namespace is a
        # project frame by symbol only (file unknown): engine phosphor::, tests DOCTEST_ANON_FUNC, spike harness soc::,
        # spike helpers f16:: / f9:: (B0 spike D3: an assert-mode abort shows the spike function as soc::…).
        for fr in frames:
            if fr['image'] == name and re.match(r'^(phosphor::|soc::|f16::|f9::|DOCTEST_ANON_FUNC)', fr['symbol'] or ''):
                project = dict(fr, source_file=None, resolved_from_basename=False, from_symbol=True)
                break
    if project is None:
        for fr in frames:  # binary built under the repo (path not anonymised)
            if fr['image_path'] and fr['image_path'].startswith(root) and fr['image'] == name:
                project = dict(fr, resolved_from_basename=False, from_symbol=True)
                break
    result = {'file': str(path), 'procName': name, 'capture_time_utc': when.isoformat(),
              'exception': exception, 'signal': exception.get('signal'), 'exception_type': exception.get('type'),
              'faulting_thread': index, 'termination': body.get('termination'), 'top_frames': frames,
              'first_project_frame': project, 'ambiguous_basenames': resolver.ambiguous,
              'other_matches': len(matches)-1}
    return write_result(run_dir, 'crash', result)


# ---------------------------------------------------------------- killed, hang
def collect_killed(run_dir, record):
    sig = record.get('signal')
    if not sig or (Path(run_dir)/'crash.json').is_file():
        return None
    try:
        name = signal_module.Signals(sig).name
    except ValueError:
        name = f'SIG{sig}'
    return write_result(run_dir, 'killed', {'signal': sig, 'signal_name': name, 'crash_report': None,
                                            'note': 'signal without a crash report (jetsam, SIGKILL or similar)'})


SAMPLE_LINE_RE = re.compile(r'^(?P<prefix>[\s+!:|]*?)(?P<count>\d+) (?P<symbol>.+?)(?:  \(in (?P<image>[^)]+)\))?'
                            r'(?: \+ \d+.*)?$')


def collect_hang(run_dir, record, top=5):
    path = Path(run_dir)/'sample.txt'
    if not path.is_file():
        return None
    lines = path.read_text(errors='replace').splitlines()
    try:
        start = next(i for i, text in enumerate(lines) if text.strip().startswith('Call graph:'))
    except StopIteration:
        start = -1
    entries = []
    for text in lines[start+1:]:
        if text.strip().startswith('Total number in stack'):
            break
        m = SAMPLE_LINE_RE.match(text)
        if m:
            entries.append({'depth': len(m['prefix']), 'count': int(m['count']), 'symbol': m['symbol'].strip(),
                            'image': m['image']})
    leaves = [e for i, e in enumerate(entries)
              if i+1 == len(entries) or entries[i+1]['depth'] <= e['depth']]
    leaves.sort(key=lambda e: -e['count'])
    result = {'sample_file': str(path), 'process': lines[0].strip() if lines else None,
              'top_stacks': [{'count': e['count'], 'symbol': e['symbol'], 'image': e['image']}
                             for e in leaves[:top]], 'entries': len(entries)}
    return write_result(run_dir, 'hang', result)


# ---------------------------------------------------------------- Metal
def load_allowlist(path=ALLOWLIST_FILE):
    return [re.compile(l) for l in Path(path).read_text().splitlines() if l]


NSERROR_RE = re.compile(r'Error Domain=(?P<domain>\S+) Code=(?P<code>-?\d+)')


def collect_metal(run_dir, record, allowlist=None):
    patterns = allowlist if allowlist is not None else load_allowlist()
    unmatched = [t for t in log_text(run_dir, record).splitlines()
                 if t.strip() and not any(p.search(t) for p in patterns)]
    if not unmatched:
        return None
    feedback, validation = [], []
    for text in unmatched:
        if 'GPU feedback failure:' in text:
            entry = {'text': text.split('GPU feedback failure:', 1)[1].strip(), 'domain': None, 'code': None}
            m = NSERROR_RE.search(text)
            if m:
                entry.update(domain=m['domain'], code=int(m['code']))
            feedback.append(entry)
        if 'Validation Error' in text:
            validation.append({'text': text.strip()[:500], 'labels': re.findall(r'"([^"]+)"', text)})
        elif 'Invalid Metal usage' in text:
            # Shader validation on stderr (MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1, B0 spike D2): names the function,
            # the offset and the buffer length.
            m = re.search(r'executing (\w+) function: "([^"]+)"', text)
            offset = re.search(r'at offset (\d+)', text)
            length = re.search(r'length:\s*(\d+)', text)
            validation.append({'text': text.strip()[:500], 'labels': [m[2]] if m else [], 'kind': 'shader-validation',
                               'stage': m[1] if m else None, 'function': m[2] if m else None,
                               'offset': int(offset[1]) if offset else None, 'buffer_length': int(length[1]) if length else None})
    return write_result(run_dir, 'metal', {'unmatched_count': len(unmatched), 'unmatched_sample': unmatched[:20],
                                           'gpu_feedback_failures': feedback, 'validation': validation})


# ---------------------------------------------------------------- report, images, gate, timing
def find_key(obj, key):
    """First value of `key` anywhere in a nested structure (tolerant lookup), else None."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def _path(obj, *keys):
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def collect_report(run_dir, record, report_path=None):
    if not report_path or not Path(report_path).is_file():
        return None
    data = json.loads(Path(report_path).read_text())
    fallback = _path(data, 'pipelines', 'measured', 'fallbackDraws')
    misses = _path(data, 'pipelines', 'measured', 'archiveMisses')
    result = {'report_file': str(report_path), 'gpu_allocations': data.get('gpu_allocations'),
              'fallbackDraws': fallback if fallback is not None else find_key(data.get('pipelines'), 'fallbackDraws'),
              'archiveMisses': misses if misses is not None else find_key(data.get('pipelines'), 'archiveMisses'),
              'overflow_frames': _path(data, 'meshlets', 'overflow_frames'),
              'transparency': data.get('transparency'), 'exit_marker': (record or {}).get('exit_marker')}
    return write_result(run_dir, 'report', result)


DIFF_RE = re.compile(r'(?P<d>\d+) of (?P<t>\d+) pixels differ \(tolerance (?P<tol>\d+)\), max delta (?P<m>\d+), '
                     r'PSNR (?P<p>[\d.]+|inf) dB')
SIZE_RE = re.compile(r'size mismatch: (\d+)x(\d+) vs (\d+)x(\d+)')


def collect_images(run_dir, record, image_diff_path=None):
    if not image_diff_path or not Path(image_diff_path).is_file():
        return None
    text = Path(image_diff_path).read_text(errors='replace')
    result = {'source': str(image_diff_path), 'differing': None, 'total': None, 'tolerance': None,
              'max_delta': None, 'psnr_db': None, 'size_mismatch': False, 'first_pixels': []}
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            result.update({k: data[k] for k in result if k in data})
            result['first_pixels'] = list(data.get('first_pixels') or [])[:16]
            text = ''
    except ValueError:
        pass
    m = DIFF_RE.search(text)
    if m:
        result.update(differing=int(m['d']), total=int(m['t']), tolerance=int(m['tol']), max_delta=int(m['m']),
                      psnr_db=None if m['p'] == 'inf' else float(m['p']))
    if SIZE_RE.search(text):
        result['size_mismatch'] = True
    if result['differing'] is None and not result['size_mismatch']:
        return None
    return write_result(run_dir, 'images', result)


def _passthrough(run_dir, name, path):
    if not path or not Path(path).is_file():
        return None
    return write_result(run_dir, name, json.loads(Path(path).read_text()))


def collect_gate(run_dir, record, gate_path=None):
    return _passthrough(run_dir, 'gate', gate_path)


def collect_timing(run_dir, record, timing_path=None):
    return _passthrough(run_dir, 'timing', timing_path)


# ---------------------------------------------------------------- system log
SYSTEM_PREDICATE = ('(eventMessage CONTAINS[c] "GPU Restart") OR (eventMessage CONTAINS[c] "GPU hang") OR '
                    '(eventMessage CONTAINS[c] "IOGPU" AND eventMessage CONTAINS[c] "timeout") OR '
                    '(process == "WindowServer" AND eventMessage CONTAINS[c] "watchdog") OR '
                    '(eventMessage CONTAINS[c] "jetsam") OR (eventMessage CONTAINS[c] "memory pressure")')


def collect_system(run_dir, record, runner=subprocess.run, skip=None):
    """Unified-log events of the run interval.  Skipped (None) when F16_SKIP_SYSTEM is set or skip=True."""
    if skip is None:
        skip = bool(os.environ.get('F16_SKIP_SYSTEM'))
    if skip or not record.get('started_utc') or not record.get('ended_utc'):
        return None
    local = lambda s: parse_time(s).astimezone().strftime('%Y-%m-%d %H:%M:%S')
    command = ['log', 'show', '--start', local(record['started_utc']), '--end', local(record['ended_utc']),
               '--style', 'ndjson', '--predicate', SYSTEM_PREDICATE]
    try:
        done = runner(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    gpu, memory = [], []
    for text in done.stdout.splitlines():
        try:
            event = json.loads(text)
        except ValueError:
            continue
        message = str(event.get('eventMessage', ''))
        entry = {'time': event.get('timestamp'), 'process': event.get('processImagePath', '').rsplit('/', 1)[-1],
                 'message': message[:300]}
        low = message.lower()
        if 'gpu restart' in low or 'gpu hang' in low or 'watchdog' in low or 'iogpu' in low:
            gpu.append(entry)
        elif 'jetsam' in low or 'memory pressure' in low:
            memory.append(entry)
    if not gpu and not memory:
        return None
    return write_result(run_dir, 'system', {'gpu_reset_events': gpu[:50], 'memory_events': memory[:50]})


# ---------------------------------------------------------------- CLI
def run_all(run_dir, only=None, reports_dir=None, procs=None, report=None, image_diff=None, gate=None, timing=None,
            added_lines=None, required_tests=(), system=False, tracked=None):
    run_dir = Path(run_dir)
    record = json.loads((run_dir/'record.json').read_text())
    jobs = {'diagnostics': lambda: collect_diagnostics(run_dir, record, added_lines),
            'tests': lambda: collect_tests(run_dir, record, required_tests),
            'sanitizer': lambda: collect_sanitizer(run_dir, record, tracked),
            'crash': lambda: collect_crash(run_dir, record, reports_dir, procs, tracked),
            'killed': lambda: collect_killed(run_dir, record),
            'hang': lambda: collect_hang(run_dir, record),
            'metal': lambda: collect_metal(run_dir, record),
            'report': lambda: collect_report(run_dir, record, report),
            'images': lambda: collect_images(run_dir, record, image_diff),
            'gate': lambda: collect_gate(run_dir, record, gate),
            'timing': lambda: collect_timing(run_dir, record, timing),
            'system': lambda: collect_system(run_dir, record, skip=not system)}
    written = []
    for name in COLLECTORS:
        if only and name not in only:
            continue
        if jobs[name]() is not None:
            written.append(f'{name}.json')
    record['collected'] = sorted(set(record.get('collected', [])) | set(written))
    (run_dir/'record.json').write_text(json.dumps(record, indent=2)+'\n')
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--only', action='append', choices=COLLECTORS)
    parser.add_argument('--reports-dir', type=Path)
    parser.add_argument('--proc', action='append', help='crash process names (repeatable)')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--image-diff', type=Path)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--timing', type=Path)
    parser.add_argument('--added-lines', type=Path, help='JSON {file: [[first, last], ...]}')
    parser.add_argument('--required-test', action='append', default=[])
    parser.add_argument('--system', action='store_true', help='also query the unified log (log show)')
    args = parser.parse_args(argv)
    added = json.loads(args.added_lines.read_text()) if args.added_lines else None
    written = run_all(args.run_dir, args.only, args.reports_dir, args.proc, args.report, args.image_diff, args.gate,
                      args.timing, added, args.required_test, args.system)
    print('collected: ' + (', '.join(written) if written else 'nothing'))


if __name__ == '__main__':
    main()
