"""Read the existing refactor plan as data. Never execute a driver from a revision."""
from collections import Counter
import json
import math
import operator
from pathlib import Path
import re

import policy
from policy import require, text
import snapshot

ROOT = ".scratch/refactoring/"
OPS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge}


def documents(sha):
    """Read ticket metadata and reported limits without checking out the requested revision."""
    paths = snapshot.git("ls-tree", "-r", "-z", "--name-only", sha, "--", ROOT + "tickets",
                         ROOT + "baseline/gates.md").decode().split("\0")
    files = [p for p in paths if p.endswith(".md")]
    raw = snapshot.git("cat-file", "--batch", data=b"".join(f"{sha}:{p}\n".encode() for p in files))
    offset = 0
    for path in files:
        end = raw.index(b"\n", offset)
        _, kind, size = raw[offset:end].split()
        require(kind == b"blob", f"Invalid phase file {path}")
        offset = end + 1 + int(size) + 1
        yield path, raw[end + 1:offset - 1].decode()


def read_plan(sha):
    tickets, prose, limits = {}, [], {}
    for path, body in documents(sha):
        if path.endswith("/gates.md"):
            section = body.partition("## Limiti")[2].split("\n## ", 1)[0]
            limits = dict(re.findall(r"(?m)^- \*\*([\w-]+)\.\*\* (.+)$", section))
            continue
        blocks = re.findall(r"(?ms)^```json plan-ticket\s*(.*?)^```", body)
        if not blocks:
            prose.append(path)
            continue
        require(len(blocks) == 1, f"Ambiguous plan ticket in {path}")
        item = json.loads(blocks[0], object_pairs_hook=policy.object_fields)
        require(isinstance(item, dict) and text(item.get("id")) and item["id"] not in tickets,
                f"Invalid or duplicate ticket in {path}")
        tickets[item["id"]] = item
    return tickets, prose, limits


def requirements(item):
    for key in ("blocked_by", "tests", "gates"):
        require(isinstance(item.get(key), list) and all(isinstance(r, dict) and text(r.get("id")) for r in item[key]),
                f"Invalid {key} in plan ticket {item['id']}")
    require(text(item.get("state")) and isinstance(item.get("needs"), list)
            and all("threshold" in gate for gate in item["gates"]), f"Incomplete plan ticket {item['id']}")
    dependencies = [edge["id"] for edge in item["blocked_by"]]
    criteria = {row["id"]: stage for key, stage in (("tests", "ready"), ("gates", "close")) for row in item[key]}
    require(len(criteria) == len(item["tests"]) + len(item["gates"]), "Duplicate ticket check id")
    return dependencies, criteria


def audit(ref):
    sha = snapshot.revision(ref)
    tickets, prose, limits = read_plan(sha)
    require(tickets, f"No structured plan tickets at {sha}")
    affected = {}
    for name, item in tickets.items():
        deps, _ = requirements(item)
        unresolved = sorted(d for d in deps if d in limits or d not in tickets)
        if unresolved:
            affected[name] = unresolved
    return dict(status="incomplete", scope="historical plan inventory only", revision=sha,
                reason="Plan metadata and reported limits alone cannot establish acceptance.",
                metrics=dict(structured=len(tickets), states=dict(Counter(t["state"] for t in tickets.values())),
                             unstructured=len(prose), reported_limits=sorted(limits), affected=affected),
                unstructured=prose, reported_limits=limits)


def number(n):
    return type(n) is int or type(n) is float and math.isfinite(n)


def freeze(spec, sha, name, dependencies):
    """Keep the original natural-language requirements beside the operational thresholds."""
    entries = spec.get("criteria", {})
    require(isinstance(entries, dict), "Expected criteria keyed by id")
    for key, rule in entries.items():
        require(text(key) and isinstance(rule, dict) and rule.keys() == {"stage", "unit", "op", "threshold"}
                and rule["stage"] in ("ready", "close") and text(rule["unit"]) and rule["op"] in tuple(OPS)
                and number(rule["threshold"]), f"Invalid numeric criterion {key}")
    tickets, prose, _ = read_plan(sha)
    reserved = tickets.keys() | {Path(p).name.partition("-")[0] for p in prose}
    require(name not in reserved or spec.get("plan_ticket", name) == name, "Cannot substitute the assigned ticket")
    name = spec.get("plan_ticket", name)
    require(text(name) and not any(Path(p).name.startswith(name + "-") for p in prose),
            "This ticket lacks structured requirements. Resolve the phase brief first.")
    if name not in tickets:
        require("plan_ticket" not in spec, "Unknown plan_ticket")
        return
    item = tickets[name]
    deps, criteria = requirements(item)
    covered = {p["id"] for p in dependencies if p and p["id"] in tickets
               and all(p[k] == tickets[p["id"]][k] for k in ("tests", "gates", "blocked_by", "needs"))}
    require(set(deps) <= covered, f"Missing or changed plan dependencies: {sorted(set(deps) - covered)}")
    for key, stage in criteria.items():
        require(entries.get(key, {}).get("stage") == stage, f"Expected {key} evidence at {stage}")
    for gate in item["gates"]:
        if re.fullmatch(r"0(?:\s*\([^)]*\))?", str(gate["threshold"])):
            rule = entries[gate["id"]]
            require(rule["threshold"] == 0 and rule["op"] == "==", f"Preserve zero tolerance for {gate['id']}")
    if "gpu-window" in item["needs"]:
        require(spec.get("gpu"), "The phase requires a device window")
    spec["plan"] = item


def evidence(spec, stage, sha, path):
    """Verify declared measurements against frozen thresholds and keep their raw logs addressable."""
    rules = {k: v for k, v in spec.get("criteria", {}).items() if v["stage"] == stage}
    if not rules and not path:
        return {}
    require(path and rules, f"Use --evidence only for the required {stage} criteria: {sorted(rules)}")
    records = json.loads(path.read_text(), object_pairs_hook=policy.object_fields)
    require(isinstance(records, dict) and records.keys() == rules.keys(), f"Expected exactly {sorted(rules)}")
    for name, rule in rules.items():
        record = records[name]
        require(isinstance(record, dict) and record.get("commit") == sha and record.get("unit") == rule["unit"]
                and number(record.get("actual")) and number(record.get("control")) and text(record.get("command"))
                and text(record.get("log")) and Path(record["log"]).is_absolute(), f"Missing or mismatched evidence for {name}")
        meets = OPS[rule["op"]]
        require(meets(record["actual"], rule["threshold"]) and not meets(record["control"], rule["threshold"]),
                f"Unmet threshold or ineffective negative control for {name}")
        log = Path(record["log"])
        require(log.stat().st_size and not log.is_symlink() and policy.digest(log) == record.get("sha256"),
                f"Raw evidence mismatch for {name}")
    return records
