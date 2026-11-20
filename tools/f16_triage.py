#!/usr/bin/env python3
"""F16 triage: one class, one owner, evidence paths and next steps per run directory (b0-spec section 2.3).

Reads `record.json` plus the collector outputs (tools/f16_collect.py) of a run directory, evaluates the ordered
rule table `tools/f16_triage_table.json` (first match wins; the order and the condition language are described
in the table itself) and writes `triage.json`:

    {class, owner, ticket, signature, evidence, next_steps}

Extra inputs: --fingerprint-manifest (a differing environment fingerprint wins over everything),
--base-ready (failing test ids known red at the brief's base), --rerun DIR2 (a passing second record after a
failing first one is `nondeterministic`, never a pass), --attribute (git blame of the located failure to a
ticket id), --route (print the routing message: owner, class, evidence, never the raw log).
Pass-through inputs the table may use, if present in the run directory: writer.json {status, detail},
merge.json {conflicts}, lint.json {findings}, gate.json, timing.json.  Stdlib only; no GPU, no network.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TABLE_FILE = HERE/'f16_triage_table.json'
TICKET_RE = re.compile(r'^(?:F16[.-])?(F16-B0|\d\d[a-c]?\d?)\b')


# ---------------------------------------------------------------- sources and conditions
def _load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


class Sources:
    def __init__(self, run_dir, ctx):
        self.run_dir = Path(run_dir)
        self.ctx = ctx
        self._cache = {}

    def get(self, name):
        if name == 'ctx':
            return self.ctx
        if name == 'log':
            if 'log' not in self._cache:
                path = self.run_dir/'log.txt'
                self._cache['log'] = path.read_text(errors='replace') if path.is_file() else ''
            return self._cache['log']
        if name not in self._cache:
            self._cache[name] = _load_json(self.run_dir/f'{name}.json')
        return self._cache[name]


def resolve(doc, path):
    """Dotted path with list indices; None when anything is missing."""
    if not path:
        return doc
    for key in path.split('.'):
        if isinstance(doc, dict):
            doc = doc.get(key)
        elif isinstance(doc, list) and key.isdigit() and int(key) < len(doc):
            doc = doc[int(key)]
        else:
            return None
        if doc is None:
            return None
    return doc


def holds(cond, sources):
    doc = sources.get(cond['src'])
    value = resolve(doc, cond.get('path', ''))
    op, want = cond['op'], cond.get('value')
    if op == 'exists':
        return doc is not None
    if op == 'absent':
        return value is None
    if op == 'eq':
        return value is not None and value == want and type(value) is type(want)
    if op == 'ne':
        return value != want
    if op == 'gt':
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value > want
    if op == 'truthy':
        return bool(value)
    if op == 'falsy':
        return not value
    if op == 'nonempty':
        return value not in (None, '', [], {})
    if op == 'regex':
        return isinstance(value, str) and re.search(want, value, re.M) is not None
    raise ValueError(f'unknown op {op!r}')


def fill(template, sources):
    def sub(match):
        name, _, path = match.group(1).partition('.')
        value = resolve(sources.get(name), path)
        if isinstance(value, list):
            value = ','.join(str(v) for v in value)
        return '?' if value is None else str(value)
    return re.sub(r'\{([^{}]+)\}', sub, template)


# ---------------------------------------------------------------- extra inputs
def fingerprint_diff(record, manifest_path):
    manifest = _load_json(manifest_path)
    if manifest is None:
        return ['manifest unreadable']
    manifest = manifest.get('fingerprint', manifest)
    actual = (record or {}).get('fingerprint') or {}
    return sorted(f'{k}: {manifest[k]} -> {actual.get(k)}' for k in manifest if manifest[k] != actual.get(k))


def read_base_ready(path):
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except ValueError:
        return {l.strip() for l in text.splitlines() if l.strip() and not l.startswith('#')}
    if isinstance(data, dict):
        data = data.get('failing') or data.get('failing_tests') or data.get('red') or []
    return set(data)


def locate(sources):
    """(file, line) of the first located failure, else None."""
    candidates = [('diagnostics', 'first_error.file', 'first_error.line'),
                  ('tests', 'failed.0.file', 'failed.0.line'),
                  ('sanitizer', 'first_project_frame.file', 'first_project_frame.line'),
                  ('crash', 'first_project_frame.source_file', 'first_project_frame.source_line'),
                  ('lint', 'findings.0.file', 'findings.0.line')]
    for src, fpath, lpath in candidates:
        doc = sources.get(src)
        file, line = resolve(doc, fpath), resolve(doc, lpath)
        if file and line:
            return str(file), int(line)
    return None


def ticket_of_subject(subject):
    m = TICKET_RE.match(subject.strip())
    return m.group(1) if m else None


def attribute(location, record):
    """Ticket id of the commit that last touched the located line (git blame), None when not attributable."""
    if not location:
        return None
    file, line = location
    cwd = Path((record or {}).get('cwd') or '.')
    path = Path(file)
    if path.is_absolute():
        try:
            path = path.relative_to(cwd)
        except ValueError:
            return None
    try:
        done = subprocess.run(['git', 'blame', '-L', f'{line},{line}', '--porcelain', '--', str(path)], cwd=cwd,
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    lines = done.stdout.splitlines()
    if not lines or set(lines[0].split()[0]) == {'0'}:  # not committed yet
        return None
    subject = next((l[len('summary '):] for l in lines if l.startswith('summary ')), '')
    return ticket_of_subject(subject)


# ---------------------------------------------------------------- triage
def triage(run_dir, table=None, manifest=None, base_ready=None, rerun=None, do_attribute=False):
    run_dir = Path(run_dir)
    table = table or json.loads(TABLE_FILE.read_text())
    record = _load_json(run_dir/'record.json')
    if record is None:
        raise SystemExit(f'{run_dir}: no readable record.json')
    ctx = {'fingerprint_diff': fingerprint_diff(record, manifest) if manifest else [],
           'rerun_passed': None, 'base_red_all': False, 'failing_tests': []}
    if rerun:
        second = _load_json(Path(rerun)/'record.json')
        ctx['rerun_passed'] = bool(second and second.get('passed'))
    sources = Sources(run_dir, ctx)
    if base_ready:
        base = read_base_ready(base_ready)
        failing = [t['name'] for t in (sources.get('tests') or {}).get('failed', [])]
        ctx['failing_tests'] = failing
        ctx['base_red_all'] = bool(failing) and all(name in base for name in failing)
    chosen = next((r for r in table['rules'] if all(holds(c, sources) for c in r['when'])), None)
    if chosen is None:
        spec = table['unclassified']
        result = {'class': spec['class'], 'owner': spec['owner'], 'ticket': None,
                  'signature': 'unclassified:' + _unseen_signature(record, run_dir),
                  'evidence': [str(run_dir/'record.json')], 'next_steps': list(spec['next_steps'])}
    else:
        owner = chosen['owner']
        for override in chosen.get('owner_overrides', []):
            if all(holds(c, sources) for c in override['when']):
                owner = override['owner']
                break
        located = locate(sources) if chosen.get('locator') or owner == 'writer' else None
        result = {'class': chosen['class'], 'owner': owner,
                  'ticket': attribute(located, record) if do_attribute and located else None,
                  'signature': fill(chosen['signature'], sources),
                  'evidence': [str(run_dir/e) for e in chosen['evidence'] if (run_dir/e).exists()]
                              or [str(run_dir/'record.json')],
                  'next_steps': [fill(s, sources) for s in chosen['next_steps']]}
        if located:
            result['location'] = {'file': located[0], 'line': located[1]}
    (run_dir/'triage.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def _unseen_signature(record, run_dir):
    parts = [f"returncode={record.get('returncode')}", f"signal={record.get('signal')}",
             f"collected={','.join(record.get('collected', []))}"]
    return ' '.join(parts)


def route_message(result):
    lines = [f"to: {result['owner']}", f"class: {result['class']}"]
    if result.get('ticket'):
        lines.append(f"ticket: {result['ticket']}")
    lines.append(f"signature: {result['signature']}")
    lines += ['evidence:'] + [f'  {e}' for e in result['evidence']]
    lines += ['next:'] + [f'  {s}' for s in result['next_steps']]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--table', type=Path, default=TABLE_FILE)
    parser.add_argument('--fingerprint-manifest', type=Path)
    parser.add_argument('--base-ready', type=Path)
    parser.add_argument('--rerun', type=Path, metavar='DIR2')
    parser.add_argument('--attribute', action='store_true')
    parser.add_argument('--route', action='store_true')
    args = parser.parse_args(argv)
    result = triage(args.run_dir, json.loads(args.table.read_text()), args.fingerprint_manifest, args.base_ready,
                    args.rerun, args.attribute)
    print(route_message(result) if args.route else json.dumps(result, indent=2))
    return 0 if result['class'] in ('pass', 'base-red') else 1


if __name__ == '__main__':
    sys.exit(main())
