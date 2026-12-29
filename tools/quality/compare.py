"""Compare profiles from one analyzer, keeping baseline debt and new findings distinct."""
from collections import Counter, defaultdict

FIELDS = ("cyclomatic", "cognitive", "statements", "nesting", "parameters", "fan_in", "fan_out", "collaborators")


def group(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["path"], row["signature"]].append(row)
    return by_key


def function_delta(before, after):
    left, right = group(before), group(after)
    changes = []
    for key in sorted(left.keys() | right.keys()):
        old, new = left[key], right[key]
        if old == new:
            continue
        row = (new or old)[0]
        if len(old) > 1 or len(new) > 1:
            changes.append(dict(path=key[0], signature=key[1], line=row["line"], change="ambiguous",
                                before=old, after=new))
            continue
        a, b = old[0] if old else {}, new[0] if new else {}
        delta = {field: b.get(field, 0) - a.get(field, 0) for field in FIELDS}
        if old and new and not any(delta.values()) and a["partial"] == b["partial"]:
            continue
        change = "changed" if old and new else "added" if new else "removed"
        changes.append(dict(path=key[0], signature=key[1], line=row["line"], change=change,
                            before=a, after=b, delta=delta))
    return sorted(changes, key=lambda x: -abs(x.get("delta", {}).get("cognitive", 0)))


def difference(rows, previous):
    def identity(f):
        # A shifted diagnostic is old debt. Count repeated occurrences separately.
        details = "" if f["rule"] == "duplication.statement-window" else f["message"]
        return f["rule"], f["path"], f.get("symbol"), details, f["severity"]
    counts = Counter(map(identity, previous))
    for f in rows:
        key = identity(f)
        if counts[key]:
            counts[key] -= 1
        else:
            yield f


def touched_peaks(rows, changed):
    """Include unchanged functions in edited files, even when total complexity fell."""
    local = [row for row in rows if row["path"] in changed]
    if not local:
        return {}
    peaks = {}
    for metric in ("cyclomatic", "cognitive"):
        row = max(local, key=lambda f: f[metric])
        peaks[metric] = {k: row[k] for k in ("path", "line", "name", "signature", metric, "partial")}
    return peaks


def compare(before, after, old_files, new_files):
    added = sorted(new_files.keys() - old_files.keys())
    deleted = sorted(old_files.keys() - new_files.keys())
    edited = sorted(p for p in old_files.keys() & new_files.keys() if old_files[p] != new_files[p])
    changed = set(added + deleted + edited)
    a, b = before["metrics"], after["metrics"]
    delta = {key: b.get(key, 0) - a.get(key, 0) for key in sorted(a.keys() | b.keys())}
    findings = list(difference(after["findings"], before["findings"]))
    functions = function_delta(before["functions"], after["functions"])
    decisions = [row["after"].get("cyclomatic", 1) - row["before"].get("cyclomatic", 1)
                 for row in functions if row["change"] != "ambiguous"]
    return dict(metrics=delta, before_metrics=a, after_metrics=b, findings=findings,
                touched_peaks=dict(before=touched_peaks(before["functions"], changed),
                                   after=touched_peaks(after["functions"], changed)),
                resolved=list(difference(before["findings"], after["findings"])),
                baseline_findings=len(before["findings"]),
                changes=dict(added=added, deleted=deleted, modified=edited),
                functions=functions, added_decisions=sum(n for n in decisions if n > 0),
                removed_decisions=-sum(n for n in decisions if n < 0),
                impacted=sorted({n["path"] for profile in (before, after) for n in profile["includes"]
                                 if changed.intersection(n["includes"])} - changed),
                coverage={"before": before["coverage"], "after": after["coverage"]})


def review(result):
    """Derive verification needs from changed paths. These are never execution approvals."""
    paths = sorted(p for group in result["changes"].values() for p in group)
    checks = {}
    for name, prefixes in (
        ("ctest", ("src/", "tests/", "CMakeLists.txt", "cmake/")),
        ("graph", ("src/rendergraph/", "src/app/engine", "src/platform/metal/metal_graph")),
        ("properties", ("src/renderer/", "src/scene/", "src/rendergraph/")),
        ("validation", ("shaders/", "src/platform/metal/", "src/renderer/", "src/app/")),
        ("visual", ("shaders/", "src/platform/metal/", "src/renderer/", "src/scene/")),
        ("variants", ("shaders/", "src/pipeline/", "src/platform/metal/pipeline")),
        ("archive", ("shaders/", "cmake/", "src/pipeline/")),
        ("reload", ("shaders/", "cmake/", "src/core/file_watcher", "src/platform/metal/shader_reloader")),
        ("self-test", ("phosphor", "tools/quality/")),
        ("states", ("src/renderer/history_registry", "tools/quality/automata.py",
                    "tools/quality/models/history.json", "tools/quality/models/shared-history.json")),
        ("prove --contract tools/quality/models/half-scale.json", ("tools/quality/models/half-scale.json",)),
    ):
        affected = [p for p in paths if p.startswith(prefixes)]
        if affected:
            checks[name] = affected
    result["suggested_checks"] = checks
