"""Independent checks for composed changes, known incidents and state witnesses."""
from hashlib import sha256
import json
from pathlib import Path
import re

import observations
import policy
from policy import require, text
import snapshot

HOLDS = Path(__file__).resolve().parents[2] / ".scratch/refactoring/evidence/holds.json"


def constraints(spec):
    for key in ("members", "repairs"):
        items = spec.get(key, {})
        require(isinstance(items, dict) and all(text(k) and text(v) for k, v in items.items()), f"Invalid {key}")
    require(all(re.fullmatch("[a-f0-9]{40}", v) for v in spec.get("members", {}).values()), "Pin full member SHAs")
    if spec.get("members") and spec.get("gpu"):
        require(any(rule["stage"] == "ready" and rule["kind"] in ("pixels", "files")
                    for rule in spec.get("criteria", {}).values()),
                "Freeze a candidate-level visual or artifact comparison before a GPU wave")
    for rule in spec.get("repairs", {}).values():
        require(spec.get("criteria", {}).get(rule, {}).get("stage") == "ready", f"Name a preflight regression for {rule}")
    require(len(set(spec.get("repairs", {}).values())) == len(spec.get("repairs", {})), "Use a separate proof per incident")
    if "state_model" in spec:
        path = spec["state_model"]
        require(text(path) and re.fullmatch(r"[\w./-]+\.json", path) and not Path(path).is_absolute()
                and ".." not in Path(path).parts, "Expected a repository-relative state model")


def model(path, base, head):
    import automata
    from proofs import decode

    def machine(sha):
        data = snapshot.git("cat-file", "blob", f"{sha}:{path}")
        value = decode(data)
        require(isinstance(value, dict), "Expected a finite state model")
        return value, sha256(data).hexdigest()

    original, old = machine(base)
    final, new = machine(head)
    result = automata.analyze(dict(original, require_minimal=False), dict(final, require_minimal=True))
    require(result["status"] == "pass" and result["comparison"]["equivalent"],
            f"Model not minimal or behavior changed: {result.get('comparison', result['findings'])}")
    return dict(result, base_digest=old, head_digest=new, path=path)


def witness(item):
    require(isinstance(item, dict) and all(text(item.get(k)) for k in ("name", "left", "right", "suffix", "out_a", "out_b"))
            and item["left"].strip() != item["right"].strip() and item["out_a"].strip() != item["out_b"].strip(),
            "Each retained distinction needs two histories and the same continuation with different outputs")
    return item["name"].strip()


def design(row, change, path):
    needed = any(p.startswith(("src/", "shaders/")) for p in change["paths"])
    if not needed and not path and "state_model" not in row["contract"]:
        return None
    require(path, "Engine changes require --design with caller, state argument and costs")
    data = observations.raw(path)
    require(isinstance(data, dict) and data.get("commit") == change["commit"]
            and all(text(data.get(k)) for k in ("observer", "domain", "invariant", "alternative", "cost", "proof")),
            "Missing observer, domain, invariant, rejected alternative, cost or proof for the exact revision")
    retained = data.get("retained", [])
    require(isinstance(retained, list) and bool(retained) != text(data.get("no_state")),
            "Explain why no state is required or distinguish every retained state")
    require(len(set(map(witness, retained))) == len(retained), "Duplicate distinction")
    require(policy.unique(data.get("callers")) and data["callers"], "Include at least one actual caller")
    for caller in data["callers"]:
        require(not caller.startswith(("/", "-")) and ".." not in Path(caller).parts
                and snapshot.git("ls-tree", "-z", change["commit"], "--", ":(literal)" + caller).startswith(b"100"),
                f"Caller missing from candidate: {caller}")
    if "state_model" in row["contract"]:
        change["model"] = model(row["contract"]["state_model"], row["base"], change["commit"])
    return data


def retired_checks(base, head):
    lines = snapshot.git("diff", "--no-ext-diff", "--no-renames", "-U0", base, head,
                         "--", "tests", "tools").decode(errors="replace").splitlines()
    pattern = re.compile(r'\b(?:TEST_CASE(?:_TEMPLATE)?\s*\(\s*"([^"]+)"|def\s+(test_\w+)\()')
    names = {"+": set(), "-": set()}
    for line in lines:
        if line[:1] in names and (match := pattern.search(line)):
            names[line[0]].add(match[1] or match[2])
    return sorted(names["-"] - names["+"])


def resolved(spec, remedy, detail):
    if not isinstance(detail, dict):
        return True
    rule = spec["criteria"][remedy]
    names = "\n".join(sorted(rule["cases"])).encode()
    return (sha256(names).hexdigest() == detail["cases_sha256"] and rule["kind"] in ("pixels", "files")
            and rule["op"] == "==" and rule["threshold"] == 0)


def holds(row, head, ancestor, registry=()):
    pinned = json.loads(HOLDS.read_text()) if HOLDS.is_file() else {}
    issues = [(sha, name, reason) for sha, entries in pinned.items() for name, reason in entries.items()
              if b" commit " in snapshot.git("cat-file", "--batch-check", data=(sha + "\n").encode())]
    for record in [row, *(r for r in registry if r["ticket"] != row["ticket"])]:
        issues += [(event["commit"], event["id"], event["reason"]) for event in record.get("incidents", [])]
    candidate = row.get("candidate", {}).get("commit", head)
    if row.get("integrated") != head:
        candidate = head
    remedies = row["contract"].get("repairs", {})
    unmet = observations.missing(row, candidate, "ready")
    inherited = set()
    for prior in registry:
        fixes = prior["contract"].get("repairs", {})
        if fixes and prior.get("closed", {}).get("accepted") and ancestor(prior["integrated"], row["base"]):
            stale = observations.missing(prior, prior["candidate"]["commit"], "ready")
            inherited.update(name for sha, name, detail in issues if name in fixes and fixes[name] not in stale
                             and ancestor(sha, prior["integrated"]) and resolved(prior["contract"], fixes[name], detail))
    if not issues:
        return []
    tree = snapshot.git("rev-parse", "--verify", head + "^{tree}")
    missing = []
    for sha, name, reason in issues:
        same = snapshot.git("rev-parse", "--verify", sha + "^{tree}") == tree
        if same:
            missing.append(f"{name}: same tree as the incident on {sha}: {reason}")
        elif name not in inherited and ancestor(sha, head):
            if name not in remedies or remedies[name] in unmet or not resolved(row["contract"], remedies[name], reason):
                missing.append(f"{name}: {reason}")
    return missing


def merge_inputs(base, head):
    """Direct side parents. Each child is checked recursively at its own exact revision."""
    lines = snapshot.git("rev-list", "--first-parent", "--merges", "--parents", f"{base}..{head}").decode().splitlines()
    return {parent for line in lines for parent in line.split()[2:]}


def member_revisions(other):
    """Unsubmitted work is still a dependency, even before its first CLI invocation."""
    tips = {r["commit"] for r in other["runs"]}
    tips.update(other[k]["commit"] for k in ("first", "candidate") if k in other)
    if Path(other["writer"]).is_dir():
        tips.add(snapshot.git("-C", other["writer"], "rev-parse", "--verify", "HEAD").decode().strip())
    return tips - {other["base"]}


def members(row, head, registry, ancestor, validate):
    """Use Git containment as well as declarations so an omitted or stale child cannot disappear."""
    declared = row["contract"].get("members", {})
    base = row["base"]
    issues = []
    for name, sha in declared.items():
        child = registry.get(name)
        if not child or name == row["ticket"]:
            issues.append(f"unknown or recursive member {name}")
            continue
        if child.get("candidate", {}).get("commit") != sha or not ancestor(sha, head) or ancestor(sha, base):
            issues.append(f"wrong member revision {name}")
            continue
        issues.extend(f"{name}: {item}" for item in validate(child))
    for other in registry.values():
        key = other["ticket"]
        if key == row["ticket"] or key in declared or "closed" in other:
            continue
        if row["ticket"] in other["contract"].get("members", {}):
            continue
        if any(ancestor(s, head) and not ancestor(s, base) for s in member_revisions(other)):
            issues.append(f"missing member {key}")
    for parent in merge_inputs(base, head):
        if not ancestor(parent, base) and parent not in declared.values():
            issues.append(f"unattributed merge parent {parent}")
    return issues
