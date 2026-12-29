"""Local coordination across worktrees. Never move a Git ref, merge or publish."""
import argparse
import assurance
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
import observations
from pathlib import Path
import re
import shlex
import tempfile
import time
import uuid

import integrations
import phase
import policy
import run_lease
from policy import require, text
import snapshot

COMMANDS = dict(start="freeze a change contract and baseline in the local Git store",
                recover="record an interruption or a documented infrastructure retry without granting a pass",
                incident="preserve an adverse result and revoke clearance",
                measure="derive a criterion and negative control from raw per-case observations",
                upgrade="add frozen case inventories to an open legacy ticket without importing verdicts",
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
    children["ready"].add_argument("--design", type=Path, help="observer, distinguishing histories, proof and cost")
    children["ready"].add_argument("--ack", help="acknowledge the amended brief after upgrading a ticket")
    for step in ("recover", "incident", "measure", "upgrade"):
        children[step].add_argument("--head", required=True, help="exact affected commit SHA")
    for step in ("recover", "incident", "upgrade"):
        children[step].add_argument("--reason", required=True)
    children["recover"].add_argument("--check", required=True)
    recovery = children["recover"].add_mutually_exclusive_group()
    recovery.add_argument("--legacy-confirm-stopped", action="store_true")
    recovery.add_argument("--infrastructure", action="store_true",
                          help="document an evidenced infrastructure failure and require a fresh run")
    children["upgrade"].add_argument("--contract", type=Path, required=True)
    children["incident"].add_argument("--artifact", type=Path, action="append", required=True)
    children["measure"].add_argument("--criterion", required=True)
    for side in ("actual", "control"):
        children["measure"].add_argument("--" + side, type=Path, required=True)
    children["audit"].add_argument("--plan-rev", help="inventory a committed refactor plan without changing the ledger")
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
def registry_lock():
    with (directory() / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def locked(name, create=False):
    """Serialize updates and publish one complete JSON object, even across worktrees."""
    path = file_for(name)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    with registry_lock():
        if create:
            require(not path.exists(), "Ticket already registered")
            record = {}
        else:
            record = load(path)
            require("closed" not in record, "Ticket is archived")
        yield record
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            json.dump(record, out, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, path)


def lease(ticket):
    return run_lease.hold(file_for(ticket).with_suffix(".running"))


def writer_here(row):
    return row["writer"] == str(Path.cwd())


def driver():
    path = Path(__file__).resolve().parents[2]
    return snapshot.git("-C", str(path), "rev-parse", "HEAD").decode().strip()


def driver_digest():
    folder = Path(__file__).resolve().parent
    inputs = [*sorted(folder.glob("*.py")), folder / "requirements.txt", assurance.HOLDS]
    return sha256("".join(p.name + policy.digest(p) for p in inputs if p.is_file()).encode()).hexdigest()


def same_driver(item):
    return item.get("driver") == driver() and item.get("driver_digest") == driver_digest()


def is_writer():
    flag = os.getenv("PHOSPHOR_NO_GPU_RUN", "").strip().lower()
    return (flag not in ("", "off", "0", "false", "no") or os.getenv("PHOSPHOR_ROLE", "").lower() == "writer"
            or any(writer_here(r) and "closed" not in r for r in all_records()))


def guard(args):
    if args.command != "run":
        return
    if args.tool in integrations.GPU:
        require(os.getenv("PHOSPHOR_ROLE") == "coordinator" and not is_writer()
                and not os.getenv("CLAUDE_CODE_AGENT_ID"),
                "A writer, reviewer or unassigned session cannot launch GPU recipes; coordinator required")
    elif args.tool in ("ctest", *integrations.DOCTEST) and is_writer():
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
    with lease(args.ticket):
        return execute_reserved(args, runner)


def execute_reserved(args, runner):
    # Reserve the check before launching it. An interruption leaves pending evidence.
    with locked(args.ticket) as row:
        sha = recording_target(row, args)
        slot = len(row["runs"])
        require(not any(r["status"] == "pending" for r in row["runs"]), "Another check is pending")
        proof = dict(commit=sha, check=policy.key(args), status="pending", pid=os.getpid(), driver=driver(),
                     driver_digest=driver_digest(),
                     started=time.time(), attempt=uuid.uuid4().hex)
        reservation = proof.copy()
        row["runs"].append(proof)
        if "integrated" not in row:
            row.pop("cleared", None)
    try:
        command = policy.refresh(args)
        guard(args)
        inputs = policy.binary(args)
        result = runner(args)
        require(clean(".") == sha and policy.binary(args) == inputs and same_driver(reservation),
                "Source, analyzer or executable changed during check")
        proof = dict(reservation, **policy.receipt(args, result, sha, inputs), refresh=command)
    except (OSError, ValueError, ImportError) as error:
        proof.update(status="incomplete", reason=str(error))
        raise
    finally:
        with locked(args.ticket) as row:
            if proof["status"] == "pending":
                proof["status"] = "incomplete"
            require(row["runs"][slot] == reservation, "Run ownership changed")
            proof["finished"] = time.time()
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
    assurance.constraints(spec)
    require(args.ticket not in spec.get("members", {}), "Self inclusion")
    report = scan(argparse.Namespace(command="inspect", head=base, min_tokens=100))
    row.update(ticket=args.ticket, writer=str(Path.cwd()), contract=spec, base=base, brief=policy.brief(spec, base),
               protocol=2, driver=driver(),
               baseline=report["metrics"], builds=writer_builds(), runs=[], reviews={})


def retried(row, failure, latest):
    """Never reclassify the failed receipt. Only a later, matching success can supersede it."""
    if not failure.get("infrastructure") or not failure.get("attempt") or not policy.intact(failure):
        return False
    if not latest.get("steps") or any(s["exit"] != 0 for s in latest["steps"]):
        return False
    if any(key not in failure or failure[key] != latest.get(key) for key in ("driver", "driver_digest", "binaries")):
        return False
    return any(event["attempt"] == failure["attempt"] and latest in row["runs"][event["from_run"]:]
               for event in row.get("infra_retries", []))


def passed(row, sha, name):
    attempts = [r for r in row["runs"] if r["commit"] == sha and r["check"] == name]
    if not attempts or not policy.valid(attempts[-1]):
        return False
    latest = attempts[-1]
    if latest.get("tests", 0) < row["contract"].get("min_cases", {}).get(name, 0):
        return False
    return all(r["status"] != "pending" and (r["status"] != "fail" or retried(row, r, latest))
               for r in attempts)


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
    return dict(commit=sha, driver=driver(), driver_digest=driver_digest(), paths=paths, report=report, builds=writer_builds())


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
    require(row.get("protocol") == 2, "Upgrade the contract before submitting a fresh candidate")
    if "migration" in row:
        require(args.ack == row["brief"]["sha256"], "Acknowledge the upgraded brief with --ack")
    require("first" in row and ancestor(row["first"]["commit"], sha), "Missing first green in candidate history")
    require(text(args.note), "Explain the final comparison")
    previous = row.get("candidate", {})
    require(previous.get("commit") != sha or not same_driver(previous), "Candidate already submitted")
    missing = missing_runs(row, sha, policy.tasks(row["contract"]))
    missing += observations.missing(row, sha, "ready") + assurance.holds(row, sha, ancestor, all_records())
    require(not missing, f"Missing checks on candidate: {missing}")
    candidate = measurements(scan, row, sha, True)
    protected = policy.protection(candidate["paths"])
    removed = assurance.retired_checks(row["base"], sha)
    require(not (protected or removed) or text(args.replacement),
            f"Explain retired checks, proof, model or ABI and replacement: {protected + removed[:12]}")
    candidate["retired_checks"] = removed
    candidate["design"] = assurance.design(row, candidate, args.design)
    delta = candidate["report"]["metrics"]
    for name, maximum in row["contract"].get("max_delta", {}).items():
        require(name in delta and delta[name] <= maximum, f"Outside agreed delta for {name}: {delta.get(name)} > {maximum}")
    if "candidate" in row:
        row.setdefault("superseded", []).append(dict(candidate=row["candidate"], reviews=row["reviews"]))
    row.update(candidate=dict(candidate, note=args.note, replacement=args.replacement,
                              brief=row["brief"]["sha256"]), reviews={})
    row.pop("cleared", None)


def dependencies(row):
    missing = []
    for name in row["contract"]["depends_on"]:
        dep = load(file_for(name))
        if (not dep.get("closed", {}).get("accepted") or archived_gaps(dep)
                or not ancestor(dep["integrated"], row["base"])):
            missing.append(f"dependency {name} must be accepted and included in base")
    return missing


def missing_evidence(row):
    sha = row["candidate"]["commit"]
    missing = missing_runs(row, sha, policy.tasks(row["contract"]))
    if row["first"]["commit"] != sha:
        missing.extend("first " + key for key in missing_runs(row, row["first"]["commit"], row["contract"]["cpu"]))
    missing += observations.missing(row, sha, "ready")
    if "integrated" in row:
        missing += observations.missing(row, row["integrated"], "close")
    return missing


def initial_stage(row):
    if row.get("incidents"):
        try:
            holds = assurance.holds(row, origin(row), ancestor)
        except (OSError, ValueError) as error:
            return "BLOCKED", [str(error)]
        if holds:
            return "BLOCKED", holds
    return ("IMPLEMENTED", ["ready"]) if "first" in row else ("PLANNED", ["checkpoint"])


def progress(row, trail=(), registry=None):
    """Recompute all outstanding checks. An integrated tree no longer depends on a live writer."""
    if "closed" in row:
        if not row["closed"]["accepted"]:
            return ("INTEGRATED_UNACCEPTED" if "integrated" in row else "ABANDONED"), []
        missing = archived_gaps(row)
        return ("EVIDENCE_LOST" if missing else "ACCEPTED"), missing
    if row["ticket"] in trail:
        return "BLOCKED", ["circular composition"]
    pending = [f"pending {r['check']} at {r['commit']}" for r in row["runs"] if r["status"] == "pending"]
    if pending:
        return "PENDING", pending
    if "candidate" not in row:
        return initial_stage(row)
    if registry is None:
        registry = {r["ticket"]: r for r in all_records()}
    return candidate_stage(row, trail, registry)


def candidate_stage(row, trail, registry):
    sha = row["candidate"]["commit"]
    holds = assurance.holds(row, row.get("integrated", sha), ancestor, registry.values())
    if holds:
        return "BLOCKED", holds
    if row.get("protocol") == 2 and not same_driver(row["candidate"]):
        recorded = row["candidate"].get("driver", "unknown")
        digest = row["candidate"].get("driver_digest", "unknown")
        retry = "" if "integrated" in row else " or repeat ready and both reviews"
        return "BLOCKED", [f"Analyzer revision or content changed. Recorded driver: {recorded}, digest: {digest}. "
                           f"Use the identical verified checkout{retry}."]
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
    axes = missing_reviews(row)
    missing = dependencies(row) + composition(row, trail, registry)
    return ("CPU_VERIFIED" if axes else "REVIEWED"), axes + missing


def missing_reviews(row):
    reviewers = {row["contract"]["owner"].strip().casefold()}
    missing = []
    for axis in policy.AXES:
        item = row["reviews"].get(axis, {})
        actor = item.get("reviewer", "").strip().casefold()
        if (not actor or actor in reviewers or item.get("verdict") != "approve"
                or item.get("base") != row["base"] or item.get("head") != row["candidate"]["commit"]):
            missing.append(axis)
        reviewers.add(actor)
    return missing


def archived_gaps(row):
    sha = row["candidate"]["commit"]
    gaps = missing_reviews(row) + missing_runs(row, row["integrated"], row["contract"].get("gpu", []))
    if row.get("protocol") == 2:
        return gaps + missing_evidence(row)
    gaps += missing_runs(row, sha, policy.tasks(row["contract"]))
    for stage in ("candidate", "closed"):
        for key, data in row[stage].get("evidence", {}).items():
            if not policy.valid(dict(status="pass", outputs={data["log"]: data["sha256"]})):
                gaps.append(key)
    return gaps


def composition(row, trail=(), registry=None):
    def validate(child):
        if child.get("protocol") != 2:
            return ["upgrade the legacy ticket and renew both verdicts"]
        state, issues = progress(child, (*trail, row["ticket"]), registry)
        return issues or ([] if state == "REVIEWED" else [state])

    if registry is None:
        registry = {r["ticket"]: r for r in all_records()}
    return assurance.members(row, row["candidate"]["commit"], registry, ancestor, validate)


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
    require(row.get("protocol") == 2, "Upgrade this historical ticket before integration")
    branch = destination()
    if not args.integrated:
        require(clean(".") == args.base, "Preflight on the agreed destination branch at the base commit")
        row["cleared"] = branch
        row["preflight"] = {"base": args.base, "head": args.head, "time": time.time()}
        return
    require(row.get("cleared") == branch and row.get("preflight", {}).get("head") == args.head,
            "Preflight the exact comparison on this destination first")
    sha = snapshot.revision(args.integrated)
    parents = snapshot.git("rev-list", "--parents", "-1", sha).decode().split()[1:]
    require(clean(".") == sha and (sha == args.head or parents == [args.base, args.head]),
            "Expected the exact fast-forward or a merge of this base and candidate")
    require(not snapshot.git("diff", "--name-only", args.head, sha), "Integrated tree differs from the reviewed tree")
    row["integrated"] = sha


def close(row, args):
    require(text(args.handoff) and text(args.residual), "Specify handoff and residuals")
    if args.abandon:
        require(not any(r["status"] == "pending" for r in row["runs"]), "Recover unfinished runs before archival")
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
    require(row.get("protocol") == 2, "Historical integration requires a fresh verification ticket")
    require(not missing_reviews(row) and not dependencies(row) and not composition(row), "Reconcile reviews and dependencies")
    row["closed"] = dict(accepted=True, handoff=args.handoff, residual=args.residual, approval=approval)


def report(row, audit, registry=None):
    stage, missing = progress(row, registry=registry)
    if not missing and stage in ("INTEGRATED", "GPU_VERIFIED"):
        missing = ["close"]
    if "closed" not in row and row.get("protocol") != 2:
        missing = [*missing, "upgrade legacy contract before gate"]
    status = "incomplete" if audit and stage != "ACCEPTED" else "pass"
    scope = "local ticket evidence only" if row.get("protocol") == 2 else "legacy record; aggregates were self-reported"
    return dict(row, stage=stage, missing=missing, status=status, scope=scope,
                metrics={"ticket": row["ticket"], "stage": stage, "missing": missing, "brief": row["brief"]["sha256"]})


def coordinator():
    require(os.getenv("PHOSPHOR_ROLE") == "coordinator" and not is_writer(),
            "Run from a separate PHOSPHOR_ROLE=coordinator checkout")


def authorize_retry(row, args):
    require(not any(r["status"] == "pending" for r in row["runs"]), "Another check is pending")
    failures = [r for r in row["runs"] if r["commit"] == args.head and r["check"] == args.check and r["status"] == "fail"]
    require(len(failures) == 1, "Expected a single failure. Repeated failures require investigation.")
    failure = failures[0]
    require(failure.get("infrastructure") and failure.get("attempt") and policy.intact(failure),
            "Missing verified infrastructure evidence; functional failures remain blocking")
    require((row.get("integrated") or origin(row)) == args.head, "Wrong recovery revision")
    events = row.setdefault("infra_retries", [])
    require(not any(e["attempt"] == failure["attempt"] for e in events), "Retry already recorded")
    events.append(dict(attempt=failure["attempt"], commit=args.head, check=args.check, time=time.time(),
                       cause=failure["infrastructure"], reason=args.reason, from_run=len(row["runs"])))


def recover(row, args):
    coordinator()
    require(text(args.reason), "Explain the interruption")
    if args.infrastructure:
        return authorize_retry(row, args)
    pending = [r for r in row["runs"] if r["status"] == "pending" and r["commit"] == args.head
               and r["check"] == args.check]
    require(len(pending) == 1, "Expected exactly one matching pending check")
    run = pending[0]
    if "attempt" not in run:
        require(args.legacy_confirm_stopped, "Confirm that the legacy check and its children are no longer running")
    row.setdefault("interruptions", []).append(dict(reservation=run.copy(), reason=args.reason, time=time.time()))
    run.update(status="incomplete", interrupted=True, finished=time.time())
    if "integrated" not in row:
        row.pop("cleared", None)


def upgrade(row, args):
    require(row.get("protocol") != 2 and "integrated" not in row, "Only open legacy tickets can be upgraded")
    require(writer_here(row) and origin(row) == args.head and text(args.reason), "Upgrade from the exact clean writer")
    require(not any(r["status"] == "pending" for r in row["runs"]), "Recover unfinished runs first")
    spec = policy.contract(args.contract)
    phase.freeze(spec, row["base"], row["ticket"], [load(file_for(n))["contract"].get("plan") for n in spec["depends_on"]])
    assurance.constraints(spec)
    for key, value in row["contract"].items():
        if key == "criteria":
            for name, old in value.items():
                require(old.items() <= spec.get("criteria", {}).get(name, {}).items(), f"Changed threshold: {name}")
        else:
            require(spec.get(key) == value, f"Changed legacy field: {key}")
    if row.get("candidate"):
        row.setdefault("superseded", []).append(dict(candidate=row["candidate"], reviews=row["reviews"]))
    row["migration"] = dict(brief=row["brief"], contract=row["contract"], reason=args.reason, commit=args.head,
                            time=time.time())
    row.pop("candidate", None)
    row.update(contract=spec, brief=policy.brief(spec, row["base"]), protocol=2, driver=driver(), reviews={})
    row.pop("cleared", None)


def archive(row):
    return directory() / "artifacts" / row["ticket"]


def incident(row, head, reason, paths):
    require(text(reason) and snapshot.revision(head) == head, "Specify full SHA and an explanation")
    known = {row.get(k, {}).get("commit") for k in ("candidate", "first")} | {row.get("integrated")}
    require(head in known or origin(row) == head, "Unrelated incident revision")
    event = dict(id=uuid.uuid4().hex, commit=head, reason=reason, time=time.time())
    row.setdefault("incidents", []).append(event)
    if "integrated" not in row:
        row.pop("cleared", None)
    try:
        event["outputs"] = observations.bundle(archive(row), paths)
    except (OSError, ValueError) as error:
        # A storage fault must never restore a green verdict.
        event["archive_error"] = str(error)


def measure(row, args):
    spec = row["contract"].get("criteria", {}).get(args.criterion)
    require(row.get("protocol") == 2 and spec, "Freeze a case inventory before collecting evidence")
    if spec["stage"] == "close":
        coordinator()
        require(row.get("integrated") == args.head and destination() == row["cleared"] and clean(".") == args.head,
                "Close-stage measurements must use the exact integration")
    else:
        require("integrated" not in row and origin(row) == args.head, "Use the clean candidate SHA")
        if not writer_here(row):
            coordinator()
        if row.get("candidate", {}).get("commit") == args.head:
            row.setdefault("previous_reviews", []).extend(row["reviews"].values())
            row["reviews"] = {}
            row.pop("cleared", None)
    device = bool(row["contract"].get("gpu")) and (spec["stage"] == "close" or spec["kind"] in ("pixels", "files"))
    record = observations.measure(archive(row), spec, args.head, args,
                                  (m for r in all_records() for m in r.get("measurements", [])), device)
    record["driver"] = driver()
    row.setdefault("measurements", []).append(record)
    if record["status"] == "fail":
        row.setdefault("incidents", []).append(dict(id=uuid.uuid4().hex, commit=args.head,
            reason=f"{args.criterion}: {record['reason']}", time=time.time(), outputs=record["outputs"]))
    result = report(row, False)
    result["status"] = record["status"]
    result["metrics"].update({k: record[k] for k in ("actual", "control", "unit") if k in record})
    if "reason" in record:
        result["reason"] = record["reason"]
    return result


def change(args, scan):
    with locked(args.ticket, args.command == "start") as row:
        if args.command == "start":
            start(row, args, scan)
        elif args.command in ("checkpoint", "ready"):
            require(writer_here(row) and "integrated" not in row, "Expected the assigned pre-integration writer")
            sha = origin(row)
            (checkpoint if args.command == "checkpoint" else ready)(row, args, sha, scan)
            require(origin(row) == sha, "Writer changed during measurements")
        elif args.command == "incident":
            incident(row, args.head, args.reason, {f"file-{i}": p for i, p in enumerate(args.artifact)})
            return dict(report(row, False), status="fail", reason=args.reason, incident=row["incidents"][-1])
        elif args.command == "measure":
            return measure(row, args)
        elif args.command in ("recover", "upgrade", "close"):
            {"recover": recover, "upgrade": upgrade, "close": close}[args.command](row, args)
        else:
            decide(row, args)
        return report(row, False)


def run(args, scan):
    if args.command == "audit":
        if args.plan_rev:
            require(not args.ticket, "Select a historical plan or a local ticket")
            return phase.audit(args.plan_rev)
        if args.ticket:
            return report(load(file_for(args.ticket)), True)
        registry = {r["ticket"]: r for r in all_records()}
        rows = [report(row, True, registry) for row in registry.values()]
        ok = rows and all(r["status"] == "pass" for r in rows)
        archived = ("ACCEPTED", "ABANDONED", "INTEGRATED_UNACCEPTED", "EVIDENCE_LOST")
        summary = {s.lower(): sum(r["stage"] == s for r in rows) for s in archived}
        summary["active"] = len(rows) - sum(summary.values())
        return dict(status="pass" if ok else "incomplete", scope="local ticket inventory", summary=summary,
                    metrics={r["ticket"]: [r["stage"], *r["missing"],
                             *(["legacy evidence"] if r.get("protocol") != 2 and r["stage"] == "ACCEPTED" else [])]
                             for r in rows})
    if args.command == "recover":
        with lease(args.ticket):
            return change(args, scan)
    return change(args, scan)
