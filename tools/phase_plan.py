#!/usr/bin/env python3
"""Phase planning tracker: validate ticket files, build the index, mirror the tickets to GitHub issues.

The tracker of a phase lives in `.scratch/<phase>/`:

  epics.json            {"phase": {...}, "epics": [{"id", "title", "summary"}], "decisions_file": "decisions.md"}
  decisions.md          one `## Dnn — title` heading per decision
  tickets/<id>-<slug>.md

A ticket starts with exactly one fenced block whose info string is `json plan-ticket` (the machine-readable part), followed by
fixed sections. The files are the only source of truth: the index and the GitHub issues are generated from them and are never
edited by hand (`.scratch/f17/method.md` section 4).

  python3 -I tools/phase_plan.py lint   [--phase f17] [--repo DIR] [--anchors]
  python3 -I tools/phase_plan.py index  [--phase f17] [--repo DIR]      # writes .scratch/<phase>/index.md
  python3 -I tools/phase_plan.py github [--phase f17] [--repo DIR] [--apply] [--gh-repo OWNER/NAME]
  python3 -I tools/phase_plan.py --self-test

`lint --anchors` also resolves every anchor of every ticket in the tree of `--repo`: an anchor names a file and a literal string
that must occur in it exactly once (a symbol, not a line number), so a base that moved shows up as a list of broken anchors, which
is the list of tickets to re-review. A ticket state beyond `draft` needs its evidence file (`reviews/<id>-*.md`,
`cold-read/<id>-*.json` with `"verdict": "pass"`): states are derived from evidence, never typed alone.

`github` prints the actions it would take; only `--apply` writes. It is idempotent: `.scratch/<phase>/github-map.json` records the
issue of every ticket, so a second run updates changed bodies and adds missing links instead of creating duplicates.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

FENCE = re.compile(r'\A```json plan-ticket[ \t]*\n(.*?)^```[ \t]*$', re.S | re.M)
TICKET_ID = re.compile(r'^(P\d\d|\d\d[a-z]?)$')
STEP = re.compile(r'^### Step (\d+) — (.+)$', re.M)
HEADING = re.compile(r'^## (.+)$', re.M)
DECISION = re.compile(r'^## (D\d\d) — (.+)$', re.M)
PRIVATE = re.compile(r'/Users/|/home/[a-z]|/private/tmp/|[\w.+-]+@[\w-]+\.(com|org|net|it)\b')

KINDS = ('planning', 'decision', 'spike', 'harness', 'contract', 'reference', 'kernel', 'integration', 'runner', 'fixture',
         'gate', 'closure')
CODE_KINDS = ('harness', 'contract', 'reference', 'kernel', 'integration', 'runner', 'fixture')
STATES = ('draft', 'reviewed', 'cold-read', 'frozen', 'merged')  # merged: on the phase branch, written, not verified
NEEDS = ('f16-merge', 'gpu-window', 'quiet-window', 'owner', 'spike')
LEVELS = ('L0', 'L1', 'L2', 'L3')
KEYS = {'id', 'title', 'epic', 'kind', 'roadmap', 'blocked_by', 'needs', 'decisions', 'owns', 'shares', 'tests', 'gates',
        'state', 'lane', 'size_waiver', 'anchors'}
REQUIRED = ('id', 'title', 'epic', 'kind', 'roadmap', 'blocked_by', 'needs', 'decisions', 'owns', 'tests', 'gates', 'state')
SECTIONS = ('Objective', 'Steps', 'Done when', 'Out of scope')
CODE_SECTIONS = ('Contracts', 'Cold-read answer key')
SHELL_TOKENS = ('|', '||', '&&', ';', '>', '>>', '<', '<<', '&', '2>', '2>&1')
MAX_STEPS = 6
MAX_OWNED = 8


class PlanError(ValueError):
    pass


def parse_ticket(text, name):
    match = FENCE.search(text)
    if not match:
        raise PlanError(f'{name}: the file must start with one ```json plan-ticket block')
    try:
        meta = json.loads(match.group(1))
    except json.JSONDecodeError as err:
        raise PlanError(f'{name}: the plan-ticket block is not JSON ({err})') from err
    if not isinstance(meta, dict):
        raise PlanError(f'{name}: the plan-ticket block must be one JSON object')
    return meta, text[match.end():].lstrip('\n')


def path_class(path):
    if path.startswith(('src/', 'shaders/', 'bench/')):
        return 'engine'
    if path.startswith('tools/'):
        return 'runner'
    return 'other'


def lint_ticket(name, meta, body, problems):
    def bad(message):
        problems.append(f'{name}: {message}')

    unknown = set(meta) - KEYS
    if unknown:
        bad(f'unknown keys {sorted(unknown)}')
    for key in REQUIRED:
        if key not in meta:
            bad(f'missing key {key!r}')
            return
    if not isinstance(meta['id'], str) or not TICKET_ID.match(meta['id']):
        bad(f'id {meta["id"]!r} is not a ticket id (NN, NNa or Pnn)')
    elif not name.startswith(meta['id'] + '-'):
        bad(f'the file name must start with "{meta["id"]}-"')
    if meta['kind'] not in KINDS:
        bad(f'kind {meta["kind"]!r} is not one of {KINDS}')
    if meta['state'] not in STATES:
        bad(f'state {meta["state"]!r} is not one of {STATES}')
    for need in meta['needs']:
        if need not in NEEDS:
            bad(f'needs {need!r} is not one of {NEEDS}')
    for edge in meta['blocked_by']:
        if not isinstance(edge, dict) or set(edge) != {'id', 'why'} or not edge['why'].strip():
            bad(f'blocked_by entry {edge!r} must be {{"id", "why"}} with a reason')
    code = meta['kind'] in CODE_KINDS
    owns = meta['owns']
    classes = {path_class(p) for p in owns} - {'other'}
    if len(classes) > 1 and not meta.get('size_waiver'):
        bad('owns both engine files (src/, shaders/, bench/) and runner files (tools/): split it into two tickets')
    if len(owns) > MAX_OWNED and not meta.get('size_waiver'):
        bad(f'owns {len(owns)} files (limit {MAX_OWNED}): split it or add size_waiver with the reason')
    if sum(p.startswith('shaders/') and p.endswith('.metal') for p in owns) > 1 and not meta.get('size_waiver'):
        bad('owns more than one shader module: split it')
    if code and not owns:
        bad(f'a {meta["kind"]} ticket must own at least one file')
    for path in owns:
        if path.startswith('/') or '..' in path.split('/'):
            bad(f'owned path {path!r} must be repo-relative')
    for anchor in meta.get('anchors', []):
        if not isinstance(anchor, dict) or set(anchor) != {'file', 'find', 'why'} or not anchor['find'].strip():
            bad(f'anchor {anchor!r} must be {{"file", "find", "why"}}')
    for test in meta['tests']:
        if not isinstance(test, dict) or not {'id', 'level', 'mutant'} <= set(test):
            bad(f'test {test!r} needs id, level and mutant (the code change that must turn it red)')
        elif test['level'] not in LEVELS:
            bad(f'test {test["id"]}: level {test["level"]!r} is not one of {LEVELS}')
        elif len(test['mutant'].strip()) < 12:
            bad(f'test {test["id"]}: the mutant must name a concrete code change')
    if code and not meta['tests']:
        bad(f'a {meta["kind"]} ticket needs at least one test with its mutant')
    for gate in meta['gates']:
        if not isinstance(gate, dict) or not {'id', 'level', 'metric', 'threshold', 'control'} <= set(gate):
            bad(f'gate {gate!r} needs id, level, metric, threshold and control')
        elif gate['level'] not in LEVELS:
            bad(f'gate {gate["id"]}: level {gate["level"]!r} is not one of {LEVELS}')
        elif not str(gate['control']).strip():
            bad(f'gate {gate["id"]}: a gate without a negative control cannot be frozen')
    for gate in meta['gates']:
        if not isinstance(gate, dict):
            continue
        for key in ('argv', 'control_argv'):
            argv = gate.get(key)
            if argv is None:
                continue
            if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
                bad(f'gate {gate.get("id")}: {key} must be a non-empty list of non-empty strings')
            elif any(a in SHELL_TOKENS or '`' in a or '$(' in a for a in argv) or argv[0] in ('rm', 'sudo', 'sh', 'bash', 'zsh'):
                bad(f'gate {gate.get("id")}: {key} uses a shell feature or a forbidden program (an argv list runs without a shell)')
        if meta['state'] in ('frozen', 'merged'):
            if str(gate.get('threshold', '')).startswith('open:'):
                bad(f'gate {gate.get("id")}: a frozen ticket cannot carry an open threshold')
            if gate.get('level') in ('L2', 'L3') and 'argv' not in gate:
                bad(f'gate {gate.get("id")}: a frozen device gate needs its argv list')
    headings = HEADING.findall(body)
    for section in SECTIONS + (CODE_SECTIONS if code else ()):
        if section not in headings:
            bad(f'missing section "## {section}"')
    steps = STEP.findall(body)
    numbers = [int(n) for n, _ in steps]
    if numbers != list(range(1, len(numbers) + 1)):
        bad(f'steps must be numbered 1..N in order (found {numbers})')
    if not steps:
        bad('at least one "### Step N — title" is required')
    if len(steps) > MAX_STEPS and not meta.get('size_waiver'):
        bad(f'{len(steps)} steps (limit {MAX_STEPS}): split it')
    chunks = STEP.split(body)[3::3]
    for (number, _), chunk in zip(steps, chunks):
        chunk = chunk.split('\n## ', 1)[0]
        labels = ('**Do:**', '**Green:**', '**Stop if:**') if code else ('**Do:**', '**Green:**')
        for label in labels:
            if label not in chunk:
                bad(f'step {number} lacks {label}')
    if code and '**Red:**' not in body:
        bad('no step states **Red:** (the failing test or command that exists before the code)')
    if PRIVATE.search(json.dumps(meta) + body):
        bad('contains an absolute home path or an e-mail address (the mirror is public)')


def load(root, phase):
    base = os.path.join(root, '.scratch', phase)
    with open(os.path.join(base, 'epics.json'), encoding='utf-8') as handle:
        config = json.load(handle)
    tickets, problems = {}, []
    folder = os.path.join(base, 'tickets')
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.md'):
            continue
        with open(os.path.join(folder, name), encoding='utf-8') as handle:
            text = handle.read()
        try:
            meta, body = parse_ticket(text, name)
        except PlanError as err:
            problems.append(str(err))
            continue
        lint_ticket(name, meta, body, problems)
        if isinstance(meta.get('id'), str):
            if meta['id'] in tickets:
                problems.append(f'{name}: id {meta["id"]} is also used by {tickets[meta["id"]]["file"]}')
            tickets[meta['id']] = {'file': name, 'meta': meta, 'body': body}
    decisions = {}
    decisions_path = os.path.join(base, config.get('decisions_file', 'decisions.md'))
    if os.path.exists(decisions_path):
        with open(decisions_path, encoding='utf-8') as handle:
            decisions = dict(DECISION.findall(handle.read()))
    return config, tickets, decisions, problems


def levels(tickets):
    """Longest chain of blockers per ticket; raises on a cycle."""
    memo, active = {}, set()

    def depth(tid):
        if tid in memo:
            return memo[tid]
        if tid in active:
            raise PlanError(f'dependency cycle through {tid}')
        active.add(tid)
        edges = [e['id'] for e in tickets[tid]['meta'].get('blocked_by', []) if isinstance(e, dict) and e.get('id') in tickets]
        memo[tid] = 1 + max((depth(e) for e in edges), default=0)
        active.discard(tid)
        return memo[tid]

    for tid in tickets:
        depth(tid)
    return memo


def lint_graph(config, tickets, decisions, problems):
    epics = {e['id'] for e in config['epics']}
    owners, gates, tests, covered, cited = {}, {}, {}, set(), set()
    for tid, ticket in tickets.items():
        meta, name = ticket['meta'], ticket['file']
        if any(key not in meta for key in REQUIRED):
            continue
        if meta['epic'] not in epics:
            problems.append(f'{name}: epic {meta["epic"]!r} is not in epics.json')
        for edge in meta['blocked_by']:
            if isinstance(edge, dict) and edge.get('id') not in tickets:
                problems.append(f'{name}: blocked by unknown ticket {edge.get("id")!r}')
        shared = set(meta.get('shares', []))
        for path in meta['owns']:
            if path in owners and path not in shared:
                problems.append(f'{name}: {path} is already owned by ticket {owners[path]} (one owner per file; '
                                'registries are per-ticket files, method.md rule R3)')
            owners.setdefault(path, tid)
        for gate in meta['gates']:
            if isinstance(gate, dict) and 'id' in gate:
                if gate['id'] in gates:
                    problems.append(f'{name}: gate {gate["id"]} is already owned by ticket {gates[gate["id"]]}')
                gates[gate['id']] = tid
        for test in meta['tests']:
            if isinstance(test, dict) and 'id' in test:
                if test['id'] in tests:
                    problems.append(f'{name}: test {test["id"]} is already owned by ticket {tests[test["id"]]}')
                tests[test['id']] = tid
        covered.update(meta['roadmap'])
        for decision in meta['decisions']:
            cited.add(decision)
            if decision not in decisions:
                problems.append(f'{name}: cites decision {decision} which decisions.md does not define')
    for task in config['phase'].get('roadmap_tasks', []):
        if task not in covered:
            problems.append(f'roadmap task {task} is covered by no ticket')
    for decision in sorted(set(decisions) - cited):
        problems.append(f'decision {decision} is cited by no ticket (who consumes it?)')
    try:
        levels(tickets)
    except PlanError as err:
        problems.append(str(err))


def lint_evidence(root, phase, tickets, problems):
    base = os.path.join(root, '.scratch', phase)

    def files(folder, tid, suffix):
        path = os.path.join(base, folder)
        return [os.path.join(path, n) for n in sorted(os.listdir(path)) if n.startswith(tid + '-') and n.endswith(suffix)] \
            if os.path.isdir(path) else []

    for tid, ticket in tickets.items():
        state = ticket['meta'].get('state')
        if state in ('reviewed', 'cold-read', 'frozen', 'merged') and not files('reviews', tid, '.md'):
            problems.append(f'{ticket["file"]}: state {state} without a review file reviews/{tid}-*.md')
        if state in ('cold-read', 'frozen', 'merged'):
            passed = False
            for path in files('cold-read', tid, '.json'):
                with open(path, encoding='utf-8') as handle:
                    passed = passed or json.load(handle).get('verdict') == 'pass'
            if not passed:
                problems.append(f'{ticket["file"]}: state {state} without a passing cold-read/{tid}-*.json')


def lint_anchors(root, tickets, problems):
    for ticket in tickets.values():
        if ticket['meta'].get('state') == 'merged':  # its own merge rewrote the anchored lines
            continue
        for anchor in ticket['meta'].get('anchors', []):
            if not isinstance(anchor, dict) or 'file' not in anchor or 'find' not in anchor:
                continue
            path = os.path.join(root, anchor['file'])
            if not os.path.exists(path):
                problems.append(f'{ticket["file"]}: anchor file {anchor["file"]} does not exist in this tree')
                continue
            with open(path, encoding='utf-8', errors='replace') as handle:
                count = handle.read().count(anchor['find'])
            if count != 1:
                problems.append(f'{ticket["file"]}: anchor {anchor["find"]!r} occurs {count} times in {anchor["file"]} '
                                '(must be exactly 1)')


def write_index(root, phase, config, tickets, decisions):
    order = levels(tickets)
    lines = [f'# {config["phase"]["title"]} — ticket index (generated)', '',
             'Generated by `tools/phase_plan.py index` from `tickets/*.md`. Do not edit: change the ticket files and '
             'regenerate. Level = longest chain of blockers (tickets of one level can be written in parallel).', '']
    counts = {}
    for ticket in tickets.values():
        counts[ticket['meta']['state']] = counts.get(ticket['meta']['state'], 0) + 1
    lines += ['**Tickets:** ' + str(len(tickets)) + ' — ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())), '']
    for epic in config['epics']:
        rows = [t for t in tickets.values() if t['meta']['epic'] == epic['id']]
        if not rows:
            continue
        lines += [f'## {epic["id"]} — {epic["title"]}', '', '| # | title | kind | level | state | needs | blocked by |',
                  '|---|---|---|---|---|---|---|']
        for ticket in sorted(rows, key=lambda t: t['meta']['id']):
            meta = ticket['meta']
            lines.append(f'| [{meta["id"]}](tickets/{ticket["file"]}) | {meta["title"]} | {meta["kind"]} | '
                         f'{order[meta["id"]]} | {meta["state"]} | {", ".join(meta["needs"]) or "—"} | '
                         f'{", ".join(e["id"] for e in meta["blocked_by"]) or "—"} |')
        lines.append('')
    lines += ['## Roadmap coverage', '', '| roadmap task | tickets |', '|---|---|']
    for task in config['phase'].get('roadmap_tasks', []):
        ids = sorted(t['meta']['id'] for t in tickets.values() if task in t['meta']['roadmap'])
        lines.append(f'| {task} | {", ".join(ids)} |')
    lines += ['', '## Decisions and their consumers', '', '| decision | title | tickets |', '|---|---|---|']
    for decision, title in sorted(decisions.items()):
        ids = sorted(t['meta']['id'] for t in tickets.values() if decision in t['meta']['decisions'])
        lines.append(f'| {decision} | {title} | {", ".join(ids)} |')
    lines += ['', '## Gates', '', '| gate | ticket | level | metric | threshold | negative control |', '|---|---|---|---|---|---|']
    for ticket in sorted(tickets.values(), key=lambda t: t['meta']['id']):
        for gate in ticket['meta']['gates']:
            lines.append(f'| {gate["id"]} | {ticket["meta"]["id"]} | {gate["level"]} | {gate["metric"]} | {gate["threshold"]} | '
                         f'{gate["control"]} |')
    lines += ['', '## Levels', '']
    for level in sorted(set(order.values())):
        lines.append(f'- **{level}**: ' + ', '.join(sorted(t for t, d in order.items() if d == level)))
    path = os.path.join(root, '.scratch', phase, 'index.md')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    return path


# ---- GitHub mirror -------------------------------------------------------------------------------------------------------------

LABELS = {
    'plan:phase': ('5319e7', 'Tracking issue of a roadmap phase (generated from the in-repo tracker)'),
    'plan:epic': ('5319e7', 'Epic of a roadmap phase (generated from the in-repo tracker)'),
    'plan:ticket': ('c5def5', 'Implementation or planning ticket (generated from the in-repo tracker)'),
    'state:draft': ('ededed', 'Ticket written, not yet reviewed'),
    'state:reviewed': ('bfdadc', 'Ticket passed an adversarial review round'),
    'state:cold-read': ('bfd4f2', 'Ticket passed the cold-read test of a writer-class agent'),
    'state:frozen': ('0e8a16', 'Ticket frozen: gates and thresholds no longer change'),
    'state:merged': ('5319e7', 'Ticket merged into the phase branch: written, not verified on the device'),
    'needs:f16-merge': ('d93f0b', 'Cannot be frozen or started before F16 is merged'),
    'needs:gpu-window': ('fbca04', 'Needs a GPU run on the device'),
    'needs:quiet-window': ('fbca04', 'Needs a timing run on a quiet machine'),
    'needs:owner': ('b60205', 'Waits for an owner decision (a default applies meanwhile)'),
    'needs:spike': ('fbca04', 'Depends on the outcome of a measured spike'),
}
for _kind in KINDS:
    LABELS[f'kind:{_kind}'] = ('1d76db', f'Ticket kind: {_kind}')


def gh(args, payload=None, apply=True):
    if not apply:
        return {}
    result = subprocess.run(['gh'] + args, input=json.dumps(payload) if payload is not None else None, capture_output=True,
                            text=True, check=False)
    if result.returncode != 0:
        raise PlanError(f'gh {" ".join(args[:4])} failed: {result.stderr.strip()[:400]}')
    return json.loads(result.stdout) if result.stdout.strip().startswith(('{', '[')) else {}


ISSUE_BODY_LIMIT = 65536


def render_issue(phase, ticket, tickets, mapping):
    meta = ticket['meta']

    def ref(tid):
        entry = mapping.get(tid)
        return f'#{entry["number"]} ({tid})' if entry else f'ticket {tid}'

    head = [f'**Epic:** {meta["epic"]} · **Kind:** `{meta["kind"]}` · **State:** `{meta["state"]}`' +
            (f' · **Lane:** {meta["lane"]}' if meta.get('lane') else ''),
            '**Roadmap:** ' + (', '.join(meta['roadmap']) or '—') + ' · **Needs:** ' + (', '.join(meta['needs']) or '—') +
            ' · **Decisions:** ' + (', '.join(meta['decisions']) or '—'), '']
    if meta['blocked_by']:
        head += ['**Blocked by**', ''] + [f'- {ref(e["id"])} — {e["why"]}' for e in meta['blocked_by']] + ['']
    if meta['owns']:
        head += ['**Files owned (nobody else edits them)**', ''] + [f'- `{p}`' for p in meta['owns']] + ['']
    steps = STEP.findall(ticket['body'])
    if steps:
        head += ['**Subtasks**', ''] + [f'- [ ] Step {n} — {title}' for n, title in steps] + ['']
    if meta['tests']:
        head += ['**Tests (each with the mutant that must turn it red)**', '', '| test | level | mutant |', '|---|---|---|']
        head += [f'| `{t["id"]}` | {t["level"]} | {t["mutant"]} |' for t in meta['tests']] + ['']
    if meta['gates']:
        head += ['**Gates**', '', '| gate | level | metric | threshold | negative control |', '|---|---|---|---|---|']
        head += [f'| {g["id"]} | {g["level"]} | {g["metric"]} | {g["threshold"]} | {g["control"]} |' for g in meta['gates']] + ['']
    foot = ['', '---', f'*Generated from `.scratch/{phase}/tickets/{ticket["file"]}` by `tools/phase_plan.py github`. '
            'The file is the source of truth: edit it and re-run the mirror; edits made here are overwritten.*']
    body = ticket['body'].rstrip()
    budget = ISSUE_BODY_LIMIT - len('\n'.join(head + ['---', ''] + foot)) - 1500
    if len(body) > budget:  # GitHub refuses an issue body above 65536 characters (HTTP 422)
        cut = max(body.rfind('\n## ', 0, budget), body.rfind('\n### ', 0, budget))
        cut = cut if cut > budget * 0.6 else body.rfind('\n', 0, budget)
        kept = body[:cut].rstrip()
        if kept.count('```') % 2:
            kept += '\n```'
        body = kept + (f'\n\n*[Truncated at {cut} of {len(body)} characters: GitHub limits an issue body to '
                                      f'{ISSUE_BODY_LIMIT} characters. The rest is in `.scratch/{phase}/tickets/{ticket["file"]}`.]*')
    return '\n'.join(head + ['---', '', body] + foot)


def mirror(root, phase, config, tickets, apply, repo):
    map_path = os.path.join(root, '.scratch', phase, 'github-map.json')
    mapping = {}
    if os.path.exists(map_path):
        with open(map_path, encoding='utf-8') as handle:
            mapping = json.load(handle)
    actions = []

    def save():
        if apply:
            with open(map_path, 'w', encoding='utf-8') as handle:
                json.dump(mapping, handle, indent=1, sort_keys=True)
                handle.write('\n')

    def upsert(key, title, body, labels, closed=False):
        state = 'closed' if closed else 'open'
        digest = hashlib.sha256((title + '\0' + body + '\0' + ','.join(sorted(labels)) + '\0' + state).encode()).hexdigest()
        entry = mapping.get(key)
        payload = {'title': title, 'body': body, 'labels': sorted(labels), 'state': state}
        if closed:
            payload['state_reason'] = 'completed'  # merged into the phase branch: written, not verified on the device
        if milestone:
            payload['milestone'] = milestone
        if entry is None:
            actions.append(f'create issue {key}: {title}')
            if apply:
                made = gh(['api', f'repos/{repo}/issues', '--method', 'POST', '--input', '-'], payload)
                mapping[key] = {'number': made['number'], 'id': made['id'], 'digest': digest, 'links': []}
                save()
                time.sleep(1.2)
        elif entry.get('digest') != digest:
            actions.append(f'update issue {key} (#{entry["number"]})')
            if apply:
                gh(['api', f'repos/{repo}/issues/{entry["number"]}', '--method', 'PATCH', '--input', '-'], payload)
                entry['digest'] = digest
                save()
                time.sleep(0.6)

    def link(kind, key, other):
        entry, target = mapping.get(key), mapping.get(other)
        tag = f'{kind}:{other}'
        if entry is None or target is None:
            actions.append(f'{kind} {key} -> {other}')
            return
        if tag in entry['links']:
            return
        actions.append(f'{kind} {key} -> {other}')
        if apply:
            if kind == 'parent':
                gh(['api', f'repos/{repo}/issues/{target["number"]}/sub_issues', '--method', 'POST', '--input', '-'],
                   {'sub_issue_id': entry['id']})
            else:
                gh(['api', f'repos/{repo}/issues/{entry["number"]}/dependencies/blocked_by', '--method', 'POST', '--input',
                    '-'], {'issue_id': target['id']})
            entry['links'].append(tag)
            save()
            time.sleep(0.5)

    milestone = mapping.get('_milestone')
    if milestone is None:
        actions.append(f'create milestone {config["phase"]["title"]}')
        if apply:
            for label, (color, description) in sorted(LABELS.items()):
                gh(['label', 'create', label, '--repo', repo, '--color', color, '--description', description, '--force'])
            made = gh(['api', f'repos/{repo}/milestones', '--method', 'POST', '--input', '-'],
                      {'title': config['phase']['title'], 'description': config['phase']['summary']})
            milestone = mapping['_milestone'] = made['number']
            save()
    prefix = config['phase']['id']
    by_epic = {e['id']: sorted((t for t in tickets.values() if t['meta']['epic'] == e['id']), key=lambda t: t['meta']['id'])
               for e in config['epics']}
    note = ('\n\n---\n*Generated from the in-repo tracker `.scratch/' + phase + '/` by `tools/phase_plan.py github`; '
            'edits made here are overwritten.*')
    epic_list = '\n'.join(f'- **{e["id"]} — {e["title"]}**: {e["summary"]} ({len(by_epic[e["id"]])} tickets)'
                          for e in config['epics'])
    upsert('_phase', f'{prefix} — {config["phase"]["title"]}', config['phase']['summary'] + '\n\n' + epic_list + note,
           ['plan:phase'])
    for epic in config['epics']:
        rows = '\n'.join(f'- `{t["meta"]["id"]}` {t["meta"]["title"]} — `{t["meta"]["kind"]}`, {t["meta"]["state"]}'
                         for t in by_epic[epic['id']])
        upsert('_epic:' + epic['id'], f'{epic["id"]} — {epic["title"]}', epic['summary'] + '\n\n' + rows + note, ['plan:epic'])
        link('parent', '_epic:' + epic['id'], '_phase')
    for _ in range(2):  # second pass: blocked-by references need every issue number
        for tid in sorted(tickets):
            ticket = tickets[tid]
            meta = ticket['meta']
            labels = ['plan:ticket', f'kind:{meta["kind"]}', f'state:{meta["state"]}'] + [f'needs:{n}' for n in meta['needs']]
            upsert(tid, f'{prefix} · {tid} · {meta["title"]}', render_issue(phase, ticket, tickets, mapping), labels,
                   closed=meta['state'] == 'merged')
    for tid in sorted(tickets):
        link('parent', tid, '_epic:' + tickets[tid]['meta']['epic'])
    for tid in sorted(tickets):
        for edge in tickets[tid]['meta']['blocked_by']:
            link('blocked', tid, edge['id'])
    return actions


# ---- self-test -----------------------------------------------------------------------------------------------------------------

GOOD = '''```json plan-ticket
{"id": "01", "title": "t", "epic": "E.0", "kind": "kernel", "roadmap": ["E.1"], "blocked_by": [], "needs": [], "decisions": ["D01"],
 "owns": ["src/a.h"], "tests": [{"id": "a.b", "level": "L1", "mutant": "swap the two weights"}],
 "gates": [{"id": "G-1", "level": "L3", "metric": "m", "threshold": "open:round-2", "control": "c"}], "state": "draft"}
```
## Objective
x
## Contracts
x
## Steps
### Step 1 — one
- **Do:** x
- **Red:** x
- **Green:** x
- **Stop if:** x
## Done when
x
## Out of scope
x
## Cold-read answer key
x
'''


def self_test():
    with tempfile.TemporaryDirectory() as root:
        base = os.path.join(root, '.scratch', 'px', 'tickets')
        os.makedirs(base)
        with open(os.path.join(root, '.scratch', 'px', 'epics.json'), 'w', encoding='utf-8') as handle:
            json.dump({'phase': {'id': 'E', 'title': 'T', 'summary': 's', 'roadmap_tasks': ['E.1']},
                       'epics': [{'id': 'E.0', 'title': 'zero', 'summary': 's'}]}, handle)
        with open(os.path.join(root, '.scratch', 'px', 'decisions.md'), 'w', encoding='utf-8') as handle:
            handle.write('## D01 — one\n')

        def run(files):
            for name in os.listdir(base):
                os.remove(os.path.join(base, name))
            for name, text in files.items():
                with open(os.path.join(base, name), 'w', encoding='utf-8') as handle:
                    handle.write(text)
            config, tickets, decisions, problems = load(root, 'px')
            lint_graph(config, tickets, decisions, problems)
            return config, tickets, decisions, problems

        config, tickets, decisions, problems = run({'01-a.md': GOOD})
        assert not problems, problems
        assert 'G-1' in open(write_index(root, 'px', config, tickets, decisions), encoding='utf-8').read()
        actions = mirror(root, 'px', config, tickets, False, 'o/r')
        assert any(a.startswith('create issue 01') for a in actions) and any(a == 'parent 01 -> _epic:E.0' for a in actions)
        second = GOOD.replace('"id": "01"', '"id": "02"').replace('"a.b"', '"a.c"').replace('"G-1"', '"G-2"')
        cases = {
            'one owner per file': {'01-a.md': GOOD, '02-b.md': second},
            'mutant': {'01-a.md': GOOD.replace('swap the two weights', 'none')},
            'lacks **Stop if:**': {'01-a.md': GOOD.replace('- **Stop if:** x\n', '')},
            'no step states **Red:**': {'01-a.md': GOOD.replace('- **Red:** x\n', '')},
            'split it into two tickets': {'01-a.md': GOOD.replace('["src/a.h"]', '["src/a.h", "tools/b.py"]')},
            'cycle': {'01-a.md': GOOD.replace('"blocked_by": []', '"blocked_by": [{"id": "01", "why": "self"}]')},
            'does not define': {'01-a.md': GOOD.replace('"D01"', '"D09"')},
            'covered by no ticket': {'01-a.md': GOOD.replace('"roadmap": ["E.1"]', '"roadmap": []')},
            'cannot carry an open threshold': {'01-a.md': GOOD.replace('"draft"', '"frozen"')},
            'public': {'01-a.md': GOOD.replace('## Objective\nx', '## Objective\n/Users/somebody/x')},
            'uses a shell feature': {'01-a.md': GOOD.replace('"control": "c"', '"control": "c", "argv": ["app", "|", "tee"]')},
            'needs its argv list': {'01-a.md': GOOD.replace('"draft"', '"frozen"').replace('open:round-2', '0.01')},
            'missing section': {'01-a.md': GOOD.replace('## Cold-read answer key\nx\n', '')},
        }
        for expected, files in cases.items():
            problems = run(files)[3]
            assert any(expected in p for p in problems), (expected, problems)
        anchored = GOOD.replace('"state": "draft"', '"state": "reviewed", "anchors": [{"file": "a.txt", "find": "needle", "why": "w"}]')
        with open(os.path.join(root, 'a.txt'), 'w', encoding='utf-8') as handle:
            handle.write('needle and needle')
        tickets = run({'01-a.md': anchored})[1]
        problems = []
        lint_evidence(root, 'px', tickets, problems)
        lint_anchors(root, tickets, problems)
        assert any('without a review file' in p for p in problems) and any('occurs 2 times' in p for p in problems), problems
        os.makedirs(os.path.join(root, '.scratch', 'px', 'reviews'))
        open(os.path.join(root, '.scratch', 'px', 'reviews', '01-r1.md'), 'w', encoding='utf-8').close()
        with open(os.path.join(root, 'a.txt'), 'w', encoding='utf-8') as handle:
            handle.write('one needle')
        problems = []
        lint_evidence(root, 'px', tickets, problems)
        lint_anchors(root, tickets, problems)
        assert not problems, problems
    print(f'self-test: 1 clean tracker and {len(cases) + 2} negative controls behave')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', nargs='?', choices=('lint', 'index', 'github'))
    parser.add_argument('--phase', default='f17')
    parser.add_argument('--repo', default='.')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--anchors', action='store_true')
    parser.add_argument('--gh-repo')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.command:
        parser.error('a command is required')
    config, tickets, decisions, problems = load(args.repo, args.phase)
    lint_graph(config, tickets, decisions, problems)
    lint_evidence(args.repo, args.phase, tickets, problems)
    if args.anchors:
        lint_anchors(args.repo, tickets, problems)
    if problems:
        print('\n'.join(problems))
        print(f'{len(problems)} problem(s) in {len(tickets)} ticket(s)')
        return 1
    if args.command == 'lint':
        print(f'{len(tickets)} tickets, {len(decisions)} decisions: 0 problems')
    elif args.command == 'index':
        print(write_index(args.repo, args.phase, config, tickets, decisions))
    else:
        if not args.gh_repo:
            parser.error('github needs --gh-repo OWNER/NAME')
        actions = mirror(args.repo, args.phase, config, tickets, args.apply, args.gh_repo)
        print('\n'.join(actions))
        print(f'{len(actions)} action(s) {"applied" if args.apply else "planned (dry run; pass --apply to write)"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
