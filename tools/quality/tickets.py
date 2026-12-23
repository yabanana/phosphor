"""Local coordination across worktrees. Never move a Git ref, merge or publish."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import tempfile

import integrations
import phase
import policy
from policy import require, text
import snapshot

COMMANDS = dict(start="freeze a change contract and baseline in the local Git store",
                checkpoint="preserve the first tested commit and its measurements",
                ready="verify the final candidate and request independent review",
                audit="show current evidence and outstanding checks",
                gate="preflight integration or record a verified integration",
                close="accept or abandon a ticket with an explicit handoff")


def add_arguments(command, review):
    children = {name: command(name, help_text) for name, help_text in COMMANDS.items()}
    for name, child in children.items():
        child.add_argument("--ticket", required=name != "audit")
    children["start"].add_argument("--contract", type=Path, required=True)
    children["start"].add_argument("--base", default="HEAD")
    children["checkpoint"].add_argument("--ack", required=True, help="brief digest from start")
    children["checkpoint"].add_argument("--witness", required=True, help="observed case and counterexample")
    children["ready"].add_argument("--note", required=True, help="caller cost, alternatives and remaining risks")
    children["ready"].add_argument("--replacement", help="retired guarantee, reason and replacement evidence")
    children["audit"].add_argument("--plan-rev", help="inventory a committed refactor plan without changing the ledger")
    for step in ("ready", "close"):
        children[step].add_argument("--evidence", type=Path, help="numeric measures and negative controls for this stage")
    review.add_argument("--ticket")
    review.add_argument("--axis", choices=policy.AXES)
    review.add_argument("--reviewer")
    review.add_argument("--verdict", choices=("approve", "changes"))
    review.add_argument("--note")
    gate = children["gate"]
    for field in ("--base", "--head"):
        gate.add_argument(field, required=True)
    gate.add_argument("--integrated", help="record a completed external merge on this checkout")
    close = children["close"]
    close.add_argument("--handoff", required=True)
    close.add_argument("--residual", required=True, help="none, or an explicitly authorized residual")
    close.add_argument("--exception", type=Path, help="document an authorized residual, never skip a check")
    close.add_argument("--abandon", action="store_true", help="archive without acceptance")


def directory():
    root = snapshot.git("rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip()
    return Path(root) / "phosphor-quality" / "v1"


def file_for(name):
    require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", name), "Use a lowercase ticket id without path separators")
    return directory() / (name + ".json")


def load(path):
    require(path.is_file(), f"Unknown ticket {path.stem}")
    data = json.loads(path.read_text())
    require(isinstance(data, dict) and data.get("ticket") == path.stem, "Ticket name mismatch")
    return data


def all_records():
    return [load(path) for path in sorted(directory().glob("*.json"))]


@contextmanager
def locked(name, create=False):
    """Serialize updates and publish one complete JSON object, even across worktrees."""
    path = file_for(name)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if create:
            require(not path.exists(), "Ticket already registered")
            record = {}
        else:
            record = load(path)
            require("closed" not in record, "Ticket is archived")
        yield record
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            json.dump(record, out, indent=2, allow_nan=False)
        os.replace(out.name, path)


def writer_here(row):
    return row["writer"] == str(Path.cwd())


def is_writer():
    flag = os.getenv("PHOSPHOR_NO_GPU_RUN", "").strip().lower()
    return (flag not in ("", "off", "0", "false", "no") or os.getenv("PHOSPHOR_ROLE", "").lower() == "writer"
            or any(writer_here(r) and "closed" not in r for r in all_records()))


def guard(args):
    if args.command != "run" or not is_writer():
        return
    require(args.tool not in integrations.GPU, "A CPU writer cannot launch GPU recipes")
    if args.tool in ("ctest", *integrations.DOCTEST):
        import writer_guard
        writer_guard.verify(args.build_dir or Path("build/release"))


def recording_target(row, args):
    sha = clean(".")
    if args.command == "run" and args.tool in integrations.GPU:
        require(destination() == row.get("cleared") and row.get("integrated") == sha, "Expected coordinator on the integrated commit")
        allowed = row["contract"].get("gpu", [])
    else:
        require(writer_here(row) and "integrated" not in row, "Expected assigned CPU writer")
        paths = policy.check_scope(row["contract"], row["base"], sha)
        if args.command == "mutation":
            require(str(args.file) in paths, "Mutate a file from this change")
        allowed = policy.tasks(row["contract"])
    require(policy.key(args) in allowed, f"Check not in contract: {policy.key(args)}")
    return sha


def execute(args, runner):
    if not args.execute:
        result = runner(args)
        command = policy.build_command(args) if args.ticket else []
        if command:
            result["steps"].insert(0, {"command": shlex.join(command)})
        return result
    guard(args)
    if not args.ticket:
        return runner(args)
    # Reserve the check before launching it. An interruption leaves pending evidence.
    with locked(args.ticket) as row:
        sha = recording_target(row, args)
        slot = len(row["runs"])
        require(not any(r["status"] == "pending" for r in row["runs"]), "Another check is pending")
        proof = dict(commit=sha, check=policy.key(args), status="pending")
        row["runs"].append(proof)
        if "integrated" not in row:
            row.pop("cleared", None)
    try:
        command = policy.refresh(args)
        guard(args)
        inputs = policy.binary(args)
        result = runner(args)
        require(clean(".") == sha and policy.binary(args) == inputs, "Source or executable changed during check")
        proof = dict(policy.receipt(args, result, sha, inputs), refresh=command)
    finally:
        with locked(args.ticket) as row:
            if proof["status"] == "pending":
                proof["status"] = "incomplete"
            row["runs"][slot] = proof
    result["receipt"] = proof
    return result


def clean(folder):
    require(not snapshot.git("-C", folder, "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"),
            "Commit the exact scoped candidate in a clean checkout before recording evidence")
    return snapshot.git("-C", folder, "rev-parse", "HEAD").decode().strip()


def ancestor(before, after):
    return snapshot.git("merge-base", before, after).decode().strip() == before


def origin(row):
    sha = clean(row["writer"])
    require(ancestor(row["base"], sha), "Base changed. Open a new ticket.")
    return sha


def start(row, args, scan):
    spec = policy.contract(args.contract)
    base = snapshot.revision(args.base)
    require(clean(".") == base, "Start at the clean, agreed base")
    require(not any(writer_here(r) and "closed" not in r for r in all_records()), "Writer already assigned")
    plans = [load(file_for(dep))["contract"].get("plan") for dep in spec["depends_on"]]
    phase.freeze(spec, base, args.ticket, plans)
    report = scan(argparse.Namespace(command="inspect", head=base, min_tokens=100))
    row.update(ticket=args.ticket, writer=str(Path.cwd()), contract=spec, base=base, brief=policy.brief(spec, base),
               baseline=report["metrics"], builds=writer_builds(), runs=[], reviews={})


def passed(row, sha, name):
    attempts = [r for r in row["runs"] if r["commit"] == sha and r["check"] == name]
    return (attempts and all(r["status"] not in ("pending", "fail") for r in attempts)
            and policy.valid(attempts[-1]))


def missing_runs(row, sha, names):
    return [name for name in names if not passed(row, sha, name)]


def measurements(scan, row, sha, final):
    spec = row["contract"]
    paths = policy.check_scope(spec, row["base"], sha)
    require(not missing_runs(row, sha, spec["cpu"]), "Missing or stale CPU evidence for this commit")
    mode = "review" if final else "diff"
    formal = any(p.endswith(("/source_proofs.py", "/proofs.py", "/formal.py", "/unsigned_expr.py")) for p in paths)
    report = scan(argparse.Namespace(command=mode, base=row["base"], head=sha, min_tokens=100, limit=10, formal=formal))
    require(report["status"] == "pass", f"Static {mode} {report['status']}. Inspect quality {mode} with the same base and head.")
    return dict(commit=sha, paths=paths, report=report, builds=writer_builds())


def writer_builds(folder="."):
    import writer_guard
    original = Path.cwd()
    try:
        os.chdir(folder)
        caches = [p for glob in ("build/CMakeCache.txt", "build/*/CMakeCache.txt", "build-*/CMakeCache.txt")
                  for p in Path.cwd().glob(glob)]
        return [writer_guard.verify(cache.parent) for cache in sorted(caches)]
    finally:
        os.chdir(original)


def checkpoint(row, args, sha, scan):
    require("first" not in row and text(args.witness), "First green is immutable and requires a witness")
    require(args.ack == row["brief"]["sha256"], "Acknowledge this exact brief and its skills")
    row["first"] = dict(measurements(scan, row, sha, False), witness=args.witness, ack=args.ack)


def ready(row, args, sha, scan):
    require("first" in row and ancestor(row["first"]["commit"], sha), "Missing first green in candidate history")
    require(text(args.note), "Explain the final comparison")
    require(row.get("candidate", {}).get("commit") != sha, "Candidate already submitted")
    missing = missing_runs(row, sha, policy.tasks(row["contract"]))
    require(not missing, f"Missing checks on candidate: {missing}")
    candidate = measurements(scan, row, sha, True)
    protected = policy.protection(candidate["paths"])
    require(not protected or text(args.replacement), f"Explain changed proof, model or ABI and replacement: {protected}")
    delta = candidate["report"]["metrics"]
    for name, maximum in row["contract"].get("max_delta", {}).items():
        require(name in delta and delta[name] <= maximum, f"Outside agreed delta for {name}: {delta.get(name)} > {maximum}")
    if "candidate" in row:
        row.setdefault("superseded", []).append(dict(candidate=row["candidate"], reviews=row["reviews"]))
    evidence = phase.evidence(row["contract"], "ready", sha, args.evidence)
    row.update(candidate=dict(candidate, note=args.note, replacement=args.replacement, evidence=evidence), reviews={})
    row.pop("cleared", None)


def dependencies(row):
    missing = []
    for name in row["contract"]["depends_on"]:
        dep = load(file_for(name))
        if not dep.get("closed", {}).get("accepted") or not ancestor(dep["integrated"], row["base"]):
            missing.append(f"dependency {name} must be accepted and included in base")
    return missing


def missing_evidence(row):
    sha = row["candidate"]["commit"]
    missing = missing_runs(row, sha, policy.tasks(row["contract"]))
    if row["first"]["commit"] != sha:
        missing.extend("first " + key for key in missing_runs(row, row["first"]["commit"], row["contract"]["cpu"]))
    logs = {item["log"]: item["sha256"] for item in row["candidate"]["evidence"].values()}
    if not policy.valid(dict(status="pass", outputs=logs)):
        missing.append("criteria evidence")
    return missing


def progress(row):
    """Recompute all outstanding checks. An integrated tree no longer depends on a live writer."""
    if "closed" in row:
        return ("ACCEPTED" if row["closed"]["accepted"] else "ABANDONED"), []
    if "candidate" not in row:
        return ("IMPLEMENTED", ["ready"]) if "first" in row else ("PLANNED", ["checkpoint"])
    sha = row["candidate"]["commit"]
    missing = missing_evidence(row)
    if "integrated" in row:
        gpu = row["contract"].get("gpu", [])
        missing += missing_runs(row, row["integrated"], gpu)
        return ("GPU_VERIFIED" if gpu and not missing else "INTEGRATED"), missing
    try:
        if origin(row) != sha:
            return "IMPLEMENTED", ["candidate changed, repeat ready and both reviews"]
        writer_builds(row["writer"])
    except (ValueError, OSError) as exc:
        return "IMPLEMENTED", [str(exc)]
    if missing:
        return "IMPLEMENTED", missing
    axes = [axis for axis in policy.AXES if row["reviews"].get(axis, {}).get("verdict") != "approve"]
    return ("CPU_VERIFIED" if axes else "REVIEWED"), axes + dependencies(row)


def review(row, args):
    require(not args.formal, "Run the static review --formal separately before recording a verdict")
    require(args.axis and args.verdict and text(args.reviewer) and text(args.note), "Specify axis, verdict, reviewer and evidence")
    name = args.reviewer.strip().casefold()
    require(name != row["contract"]["owner"].strip().casefold(), "Self-review is not independent")
    for axis, entry in row["reviews"].items():
        require(axis == args.axis or name != entry["reviewer"], "Choose distinct reviewers")
    if args.axis in row["reviews"]:
        row.setdefault("previous_reviews", []).append(row["reviews"][args.axis])
    row["reviews"][args.axis] = dict(axis=args.axis, reviewer=name, verdict=args.verdict,
                                     note=args.note, base=args.base, head=args.head)
    row.pop("cleared", None)


def destination():
    require(not is_writer(), "A writer cannot act as the integration coordinator")
    branch = snapshot.git("branch", "--show-current").decode().strip()
    require(branch, "Use a named destination branch, not a detached checkout")
    return branch


def decide(row, args):
    stage, missing = progress(row)
    require(stage in ("CPU_VERIFIED", "REVIEWED"), f"Candidate not ready: {missing}")
    require((args.base, args.head) == (row["base"], row["candidate"]["commit"]),
            "Provide full, exact --base and --head commit ids")
    if args.command == "review":
        return review(row, args)
    require(not missing, f"Blocked by {missing}")
    branch = destination()
    if not args.integrated:
        require(clean(".") == args.base, "Preflight on the agreed destination branch at the base commit")
        row["cleared"] = branch
        return
    require(row.get("cleared") == branch, "Preflight the exact comparison on this destination first")
    sha = snapshot.revision(args.integrated)
    parents = snapshot.git("rev-list", "--parents", "-1", sha).decode().split()[1:]
    require(clean(".") == sha and (sha == args.head or parents == [args.base, args.head]),
            "Expected the exact fast-forward or a merge of this base and candidate")
    require(not snapshot.git("diff", "--name-only", args.head, sha), "Integrated tree differs from the reviewed tree")
    row["integrated"] = sha


def close(row, args):
    require(text(args.handoff) and text(args.residual), "Specify handoff and residuals")
    if args.abandon:
        row["closed"] = dict(accepted=False, handoff=args.handoff, residual=args.residual)
        return
    stage, missing = progress(row)
    require(stage in ("INTEGRATED", "GPU_VERIFIED") and not missing, f"Integration or device evidence missing: {missing}")
    require(destination() == row["cleared"] and clean(".") == row["integrated"], "Close on the exact integration")
    approval = None
    if args.residual != "none":
        require(args.exception, "Document the authorized residual or resolve it first")
        approval = json.loads(args.exception.read_text(), object_pairs_hook=policy.object_fields)
        require(isinstance(approval, dict) and approval.get("commit") == row["integrated"]
                and approval.get("residual") == args.residual and all(text(approval.get(k)) for k in ("by", "reason", "reference"))
                and approval["by"].strip().casefold() != row["contract"]["owner"].strip().casefold(),
                "Require a matching, independently authorized exception")
    evidence = phase.evidence(row["contract"], "close", row["integrated"], args.evidence)
    row["closed"] = dict(accepted=True, handoff=args.handoff, residual=args.residual, approval=approval, evidence=evidence)


def report(row, audit):
    stage, missing = progress(row)
    if not missing and stage in ("INTEGRATED", "GPU_VERIFIED"):
        missing = [k for k, rule in row["contract"].get("criteria", {}).items() if rule["stage"] == "close"] + ["close"]
    status = "incomplete" if audit and stage != "ACCEPTED" else "pass"
    return dict(row, stage=stage, missing=missing, status=status, scope="local ticket evidence only",
                metrics={"ticket": row["ticket"], "stage": stage, "missing": missing, "brief": row["brief"]["sha256"]})


def run(args, scan):
    if args.command == "audit":
        if args.plan_rev:
            require(not args.ticket, "Select a historical plan or a local ticket")
            return phase.audit(args.plan_rev)
        if args.ticket:
            return report(load(file_for(args.ticket)), True)
        rows = [report(row, True) for row in all_records()]
        ok = rows and all(r["status"] == "pass" for r in rows)
        return dict(status="pass" if ok else "incomplete", scope="local ticket inventory",
                    metrics={r["ticket"]: [r["stage"], *r["missing"]] for r in rows})
    with locked(args.ticket, args.command == "start") as row:
        if args.command == "start":
            start(row, args, scan)
        elif args.command in ("checkpoint", "ready"):
            require(writer_here(row) and "integrated" not in row, "Expected the assigned pre-integration writer")
            sha = origin(row)
            (checkpoint if args.command == "checkpoint" else ready)(row, args, sha, scan)
            require(origin(row) == sha, "Writer changed during measurements")
        elif args.command == "close":
            close(row, args)
        else:
            decide(row, args)
        return report(row, False)
