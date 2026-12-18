#!/usr/bin/env bash
# F16-B0 trap linter driver (.scratch/f16/b0-spec.md section 4.4).
#
#   tools/f16_trap_lint.sh [--base REF] [--json FILE] [--all]
#
# Default mode: scans the C++/ObjC++/MSL files changed between REF (default: merge-base of HEAD and
# phase/f16) and the working tree (including untracked files) with tools/semgrep/phosphor-traps.yml and
# keeps only the findings on lines ADDED by the diff. Prints `file:line: rule: message`; exit 1 on any
# finding, 0 otherwise, 2 on a usage or tool error.
# --all: scans every tracked source file and reports every finding (report only, always exit 0 unless the
# tool itself fails).
#
# Waiver: a finding on line L is waived only when line L (or L-1) carries `nosemgrep: <rule>` AND the line
# of that comment (or the line above it) carries `F16-EXCEPTION(<ticket id>): <reason>`. A `nosemgrep`
# without such a note is reported as `missing-exception-note`. Waived findings go to stderr and --json.
# semgrep runs with --disable-nosem: its own nosemgrep handling is never trusted.
# Offline by construction: --metrics=off, no registry configs, no version check.
set -euo pipefail

base=""
json_out=""
scan_all=0
while [ $# -gt 0 ]; do
    case "$1" in
        --base) [ $# -ge 2 ] || { echo "f16_trap_lint: --base needs a value" >&2; exit 2; }; base="$2"; shift 2 ;;
        --json) [ $# -ge 2 ] || { echo "f16_trap_lint: --json needs a value" >&2; exit 2; }; json_out="$2"; shift 2 ;;
        --all) scan_all=1; shift ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "f16_trap_lint: unknown argument: $1" >&2; exit 2 ;;
    esac
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rules="$script_dir/semgrep/phosphor-traps.yml"
[ -f "$rules" ] || { echo "f16_trap_lint: missing $rules" >&2; exit 2; }
command -v semgrep >/dev/null 2>&1 || { echo "f16_trap_lint: semgrep not on PATH" >&2; exit 2; }
root="$(git rev-parse --show-toplevel)" || { echo "f16_trap_lint: not inside a git repository" >&2; exit 2; }
cd "$root"

if [ "$scan_all" -eq 0 ] && [ -z "$base" ]; then
    base="$(git merge-base HEAD phase/f16)" || { echo "f16_trap_lint: cannot compute merge-base HEAD phase/f16 (use --base)" >&2; exit 2; }
fi

export F16_LINT_BASE="$base" F16_LINT_ALL="$scan_all" F16_LINT_JSON="$json_out" F16_LINT_RULES="$rules"
export SEMGREP_ENABLE_VERSION_CHECK=0

exec python3 -I -c '
import json, os, re, subprocess, sys

base = os.environ["F16_LINT_BASE"]
scan_all = os.environ["F16_LINT_ALL"] == "1"
json_out = os.environ["F16_LINT_JSON"]
rules = os.environ["F16_LINT_RULES"]

SRC_EXT = (".cpp", ".cc", ".cxx", ".mm", ".h", ".hpp", ".metal", ".inc")
ROOTS = ("src/", "tests/", "bench/", "shaders/", "tools/")
SKIP = ("tools/semgrep/tests/", "tools/apple-sdk-stubs/", "tools/testdata/", "tools/patches/")


def git(*args):
    r = subprocess.run(("git",) + args, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write("f16_trap_lint: git %s failed: %s\n" % (" ".join(args), r.stderr.strip()))
        sys.exit(2)
    return r.stdout


def wanted(p):
    return p.endswith(SRC_EXT) and p.startswith(ROOTS) and not p.startswith(SKIP) and os.path.isfile(p)


untracked = [p for p in git("ls-files", "--others", "--exclude-standard").split("\n") if p]
added = {}  # path -> set of added line numbers (None = every line)
if scan_all:
    files = [p for p in git("ls-files").split("\n") if p] + untracked
    files = sorted(set(p for p in files if wanted(p)))
    for p in files:
        added[p] = None
else:
    names = [p for p in git("diff", "--name-only", "--diff-filter=ACMR", base).split("\n") if p]
    files = sorted(set(p for p in names + untracked if wanted(p)))
    for p in files:
        added[p] = set()
    for p in untracked:
        if p in added:
            added[p] = None
    tracked = [p for p in files if added[p] is not None]
    if tracked:
        diff = git("diff", "-U0", "--no-color", "--no-ext-diff", base, "--", *tracked)
        cur = None
        for line in diff.split("\n"):
            if line.startswith("+++ "):
                path = line[4:]
                cur = path[2:] if path.startswith("b/") else None
            elif line.startswith("@@") and cur in added and added[cur] is not None:
                m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
                if m:
                    start = int(m.group(1))
                    count = 1 if m.group(2) is None else int(m.group(2))
                    added[cur].update(range(start, start + count))

findings = []
waived = []
src_cache = {}


def lines_of(p):
    if p not in src_cache:
        with open(p, encoding="utf-8", errors="replace") as fh:
            src_cache[p] = fh.read().split("\n")
    return src_cache[p]


def is_added(p, lo, hi):
    a = added.get(p)
    return a is None or any(n in a for n in range(lo, hi + 1))


raw = []
if files:
    cmd = ["semgrep", "scan", "--config", rules, "--json", "--quiet", "--metrics=off",
           "--disable-version-check", "--disable-nosem", "--no-git-ignore", "--timeout", "30"] + files
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        data = json.loads(r.stdout)
    except ValueError:
        sys.stderr.write("f16_trap_lint: semgrep failed (exit %d): %s\n" % (r.returncode, r.stderr.strip()[-800:]))
        sys.exit(2)
    for e in data.get("errors", []):
        if e.get("level") == "error" and e.get("type") != "PartialParsing":
            sys.stderr.write("f16_trap_lint: semgrep error: %s\n" % str(e.get("message", e))[:300])
            sys.exit(2)
    raw = data.get("results", [])

EXC = re.compile(r"F16-EXCEPTION\(([^)\s][^)]*)\):\s*(\S.*)")
NOSEM = re.compile(r"nosemgrep\b(?::\s*([A-Za-z0-9_.,\s-]+))?")


def note_near(p, ln):
    """Exception note on line ln or ln-1 (1-based): returns (ticket, reason) or None."""
    ls = lines_of(p)
    for k in (ln, ln - 1):
        if 1 <= k <= len(ls):
            m = EXC.search(ls[k - 1])
            if m:
                return m.group(1), m.group(2).strip()
    return None


def nosem_rules(text):
    out = set()
    for m in NOSEM.finditer(text):
        for tok in (m.group(1) or "").replace(",", " ").split():
            out.add(tok.rsplit(".", 1)[-1])
    return out


for res in raw:
    p = res["path"]
    lo, hi = res["start"]["line"], res["end"]["line"]
    if not is_added(p, lo, hi):
        continue
    rule = res["check_id"].rsplit(".", 1)[-1]
    msg = " ".join(res["extra"]["message"].split())
    item = {"file": p, "line": lo, "rule": rule, "message": msg, "severity": res["extra"]["severity"]}
    ls = lines_of(p)
    ok = None
    for k in (lo, lo - 1):
        if 1 <= k <= len(ls) and rule in nosem_rules(ls[k - 1]):
            n = note_near(p, k)
            if n:
                ok = n
                break
    if ok:
        item["ticket"], item["reason"] = ok
        waived.append(item)
    else:
        findings.append(item)

# A nosemgrep without an F16 exception note is itself a finding.
for p in files:
    ls = lines_of(p)
    for i, text in enumerate(ls, 1):
        if "nosemgrep" in text and is_added(p, i, i) and not note_near(p, i):
            findings.append({"file": p, "line": i, "rule": "missing-exception-note", "severity": "ERROR",
                             "message": "nosemgrep needs an F16-EXCEPTION(<ticket id>): <reason> note on the same line or the line above"})

findings.sort(key=lambda f: (f["file"], f["line"], f["rule"]))
for f in findings:
    print("%s:%d: %s: %s" % (f["file"], f["line"], f["rule"], f["message"]))
for w in waived:
    sys.stderr.write("waived %s:%d: %s (%s): %s\n" % (w["file"], w["line"], w["rule"], w["ticket"], w["reason"]))
if json_out:
    with open(json_out, "w") as fh:
        json.dump({"mode": "all" if scan_all else "diff", "base": base, "files_scanned": len(files),
                   "findings": findings, "waived": waived}, fh, indent=2)
        fh.write("\n")
sys.exit(1 if findings and not scan_all else 0)
'
