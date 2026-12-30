#!/usr/bin/env python3
"""Writer audit (F16 b0-spec 3.4): snapshot at a writer's start, binding check after every writer turn.

  f16_writer_audit.py snapshot --slot PATH --ticket ID --phase-worktree PATH --main-checkout PATH
                               --other-slot PATH --out FILE
  f16_writer_audit.py check --snapshot FILE --brief-base SHA [--watch-log FILE] [--lock-log FILE]
                            [--ips-dir DIR] [--set FILE]
check prints {"passed": bool, "failures": [{"item", "evidence"}]} and exits 1 on any failure.

Items: phase-worktree, main-checkout, other-slot (status fingerprint and HEAD unchanged), slot-branch
(f16/<ID>), slot-base (brief base is an ancestor of HEAD), remote-refs, remote-reflogs (no push or fetch),
ips (no GPU-process .ips file newer than the snapshot), gpu-watch (no offender in the interval),
watch-coverage (heartbeats prove the watch was running), lock-log (every build in the slot, found as a
build log or a .ninja_log update in the interval, is covered by a heavy-lock record of that slot).
A path that cannot be inspected is a failure, never a pass.
"""
import argparse
import datetime
import glob
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GIT_ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
MAX_HASH_BYTES = 64 * 1024 * 1024


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def git(path, *args, check=True):
    r = subprocess.run(["git", "-C", path] + list(args), capture_output=True, env=GIT_ENV)
    if check and r.returncode != 0:
        raise RuntimeError("git %s failed in %s: %s" % (" ".join(args), path, r.stderr.decode(errors="replace").strip()))
    return r


def file_digest(path):
    try:
        st = os.lstat(path)
        if os.path.islink(path):
            return "link:" + os.readlink(path)
        if st.st_size > MAX_HASH_BYTES:
            return "big:%d:%d" % (st.st_size, st.st_mtime_ns)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as e:
        return "error:%s" % e


def tree_state(path):
    """HEAD, branch, porcelain status and a fingerprint of the dirty content (tracked diff and untracked files)."""
    try:
        head = git(path, "rev-parse", "HEAD").stdout.decode().strip()
        branch = git(path, "branch", "--show-current").stdout.decode().strip()
        status = git(path, "status", "--porcelain", "--untracked-files=all").stdout.decode().splitlines()
        diff = hashlib.sha256(git(path, "diff", "HEAD", "--binary").stdout).hexdigest()
        untracked = git(path, "ls-files", "--others", "--exclude-standard", "-z").stdout.decode().split("\0")
        untracked = {u: file_digest(os.path.join(path, u)) for u in untracked if u}
    except RuntimeError as e:
        return {"error": str(e)}
    return {"head": head, "branch": branch, "status": status, "diff_sha256": diff, "untracked": untracked}


def common_dir(path):
    out = git(path, "rev-parse", "--git-common-dir").stdout.decode().strip()
    return os.path.realpath(out if os.path.isabs(out) else os.path.join(path, out))


def remote_state(paths):
    """Remote-tracking refs and the text of their reflogs, per distinct repository."""
    state = {}
    for p in paths:
        try:
            cd = common_dir(p)
        except RuntimeError as e:
            state[p] = {"error": str(e)}
            continue
        if cd in state:
            continue
        refs = git(p, "for-each-ref", "refs/remotes", "--format=%(refname) %(objectname)").stdout.decode().splitlines()
        logs = {}
        base = os.path.join(cd, "logs", "refs", "remotes")
        for root, _dirs, files in os.walk(base):
            for fn in files:
                fp = os.path.join(root, fn)
                with open(fp, "rb") as f:
                    logs[os.path.relpath(fp, base)] = hashlib.sha256(f.read()).hexdigest()
        # No digest of packed-refs: git's automatic pack-refs rewrites it (packing local branches, or moving a loose
        # remote ref into it with the same value) without any push or fetch (residue W9-R3). for-each-ref above already
        # resolves every remote-tracking ref, loose or packed, so a moved remote ref is still caught.
        state[cd] = {"refs": sorted(refs), "reflogs": logs}
    return state


def cmd_snapshot(args):
    paths = {"phase-worktree": args.phase_worktree, "main-checkout": args.main_checkout}
    # Wave 1: with two writers running at once the other slot changes legitimately; omit --other-slot then (each slot's
    # binding ready scope check catches a write into the other slot's files).
    if args.other_slot:
        paths["other-slot"] = args.other_slot
    snap = {"version": 1, "ticket": args.ticket, "phase": args.phase, "slot": os.path.abspath(args.slot), "started_utc": utc_now(),
            "paths": {k: os.path.abspath(v) for k, v in paths.items()},
            "trees": {k: tree_state(os.path.abspath(v)) for k, v in paths.items()},
            "remote": remote_state([os.path.abspath(args.slot)] + [os.path.abspath(v) for v in paths.values()])}
    with open(args.out, "w") as f:
        json.dump(snap, f, indent=1, sort_keys=True)
    print("snapshot written: %s" % args.out)
    return 0


def diff_tree(before, after):
    if "error" in after:
        return "cannot inspect now: %s" % after["error"]
    if "error" in before:
        return "could not be inspected at the snapshot: %s" % before["error"]
    notes = []
    if before["head"] != after["head"]:
        notes.append("HEAD %s -> %s" % (before["head"][:12], after["head"][:12]))
    if before["branch"] != after["branch"]:
        notes.append("branch %r -> %r" % (before["branch"], after["branch"]))
    if before["status"] != after["status"]:
        gone = sorted(set(before["status"]) - set(after["status"]))
        new = sorted(set(after["status"]) - set(before["status"]))
        notes.append("status changed (added %s, removed %s)" % (new[:5], gone[:5]))
    if before["diff_sha256"] != after["diff_sha256"]:
        notes.append("content of tracked changes differs")
    changed = sorted(k for k in set(before["untracked"]) | set(after["untracked"])
                     if before["untracked"].get(k) != after["untracked"].get(k))
    if changed:
        notes.append("untracked files changed: %s" % changed[:5])
    return "; ".join(notes) or None


def parse_stamp_name(path):
    m = re.match(r"^(?P<preset>.+)-(?P<stamp>\d{8}T\d{6}\.\d{6}Z)\.log$", os.path.basename(path))
    return (m.group("preset"), m.group("stamp")) if m else (None, None)


def lock_records(lock_log):
    """Pairs of acquisition and release (released_utc None while open) from the lock log."""
    opened, out = {}, []
    with open(lock_log) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            key = (r.get("runner_pid"), r.get("acquired_utc"))
            if r.get("event") == "acquired":
                opened[key] = dict(r, released_utc=None)
                out.append(opened[key])
            elif r.get("event") == "released":
                if key in opened:
                    opened[key]["released_utc"] = r.get("released_utc")
                else:
                    out.append(dict(r))
    return out


def check(snap, brief_base, watch_log, lock_log, ips_dir, set_path):
    gpw = load_module("gpu_process_watch")
    gset = gpw.load_set(set_path)
    fails = []
    warnings = []

    def fail(item, evidence):
        fails.append({"item": item, "evidence": evidence})

    since = snap["started_utc"]
    until = utc_now()
    slot = snap["slot"]

    for name in [n for n in ("phase-worktree", "main-checkout", "other-slot") if n in snap["trees"]]:
        before, after = snap["trees"][name], tree_state(snap["paths"][name])
        note = diff_tree(before, after)
        if not note:
            continue
        # Review B0: the owner works in the main checkout, so content edits there during a writer run are reported as a
        # warning (for Opus to look at), not blamed on the writer; a moved HEAD or branch still fails.
        same_ref = "error" not in before and "error" not in after and \
            before["head"] == after["head"] and before["branch"] == after["branch"]
        if name == "main-checkout" and same_ref:
            warnings.append({"item": name, "evidence": "%s: %s" % (snap["paths"][name], note)})
        else:
            fail(name, "%s: %s" % (snap["paths"][name], note))

    try:
        branch = git(slot, "branch", "--show-current").stdout.decode().strip()
        want = "%s/%s" % (snap.get("phase", "f16"), snap["ticket"])
        if branch != want:
            fail("slot-branch", "slot %s is on %r, expected %r" % (slot, branch, want))
        r = git(slot, "merge-base", "--is-ancestor", brief_base, "HEAD", check=False)
        if r.returncode != 0:
            fail("slot-base", "brief base %s is not an ancestor of the slot HEAD%s" % (
                brief_base, "" if r.returncode == 1 else " (git error: %s)" % r.stderr.decode().strip()))
    except RuntimeError as e:
        fail("slot-branch", str(e))

    before, after = snap["remote"], remote_state([slot] + list(snap["paths"].values()))
    for repo in sorted(set(before) | set(after)):
        b, a = before.get(repo, {}), after.get(repo, {})
        if "error" in a or "error" in b:
            fail("remote-refs", "%s: cannot inspect (%s)" % (repo, a.get("error") or b.get("error")))
            continue
        if b.get("refs") != a.get("refs"):
            fail("remote-refs", "%s: remote-tracking refs changed (before %s, after %s)" % (
                repo, b.get("refs"), a.get("refs")))
        if b.get("reflogs") != a.get("reflogs"):
            names = sorted(k for k in set(b.get("reflogs", {})) | set(a.get("reflogs", {}))
                           if b.get("reflogs", {}).get(k) != a.get("reflogs", {}).get(k))
            fail("remote-reflogs", "%s: reflog of remote-tracking refs changed: %s" % (repo, names))

    if ips_dir and os.path.isdir(ips_dir):
        lo = gpw.parse_utc(since).timestamp()
        for fp in sorted(glob.glob(os.path.join(ips_dir, "*.ips"))):
            if os.path.getmtime(fp) >= lo - 1 and gpw.ips_name_matches(os.path.basename(fp), gset):
                fail("ips", "GPU-process report in the interval: %s" % fp)
    elif ips_dir:
        fail("ips", "ips directory %s does not exist" % ips_dir)

    if watch_log:
        # Re-judge every logged offender with the CURRENT process set (the set is versioned; a watch started with an
        # older, over-broad set must not fail a writer for a process the set no longer calls a GPU process).
        offs = [o for o in gpw.offenders_between(watch_log, since, until)
                if gpw.match_process(o.get("comm", ""), o.get("args", ""), gset)]
        for o in offs:
            fail("gpu-watch", "%s pid %s (%s) seen %s: %s" % (o.get("match"), o.get("pid"), o.get("comm"),
                                                           o.get("seen_utc"), o.get("args", "")[:160]))
        cov = gpw.coverage_failure(watch_log, since, until)
        if cov:
            fail("watch-coverage", cov)

    if lock_log:
        check_builds(slot, since, until, lock_log, fail)
    check.warnings = warnings
    return fails


def check_builds(slot, since, until, lock_log, fail):
    gpw = load_module("gpu_process_watch")
    recs = lock_records(lock_log) if os.path.exists(lock_log) else []   # missing log: every build is uncovered
    slotname = os.path.basename(slot)
    mine = [r for r in recs if str(r.get("holder", "")).startswith("build:")
            and str(r.get("holder", "")).endswith(":" + slotname)]
    lo, hi = gpw.parse_utc(since), gpw.parse_utc(until)
    for fp in sorted(glob.glob(os.path.join(slot, "build", "f16-build-logs", "*.log"))):
        preset, stamp = parse_stamp_name(fp)
        if not stamp:
            fail("lock-log", "build log with an unparsable name: %s" % fp)
            continue
        when = datetime.datetime.strptime(stamp, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=datetime.timezone.utc)
        if not lo - datetime.timedelta(seconds=1) <= when <= hi:
            continue
        ok = any(r.get("holder") == "build:%s:%s" % (preset, slotname) and
                 re.sub(r"[:-]", "", r.get("acquired_utc", "")) == stamp for r in mine)
        if not ok:
            fail("lock-log", "build log %s has no matching heavy-lock record (build:%s:%s acquired %s)" % (
                fp, preset, slotname, stamp))
    for fp in sorted(glob.glob(os.path.join(slot, "build", "*", ".ninja_log"))):
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(fp), datetime.timezone.utc)
        if not lo <= mtime <= hi:
            continue
        covered = False
        for r in mine:
            a = gpw.parse_utc(r["acquired_utc"])
            b = gpw.parse_utc(r["released_utc"]) if r.get("released_utc") else hi
            if a - datetime.timedelta(seconds=1) <= mtime <= b + datetime.timedelta(seconds=5):
                covered = True
                break
        if not covered:
            fail("lock-log", "%s was updated at %s outside any heavy-lock build record of slot %s" % (
                fp, mtime.strftime("%Y-%m-%dT%H:%M:%SZ"), slotname))


def cmd_check(args):
    with open(args.snapshot) as f:
        snap = json.load(f)
    fails = check(snap, args.brief_base, args.watch_log, args.lock_log, args.ips_dir,
                  args.set or os.path.join(HERE, "f16_gpu_process_set.json"))
    print(json.dumps({"passed": not fails, "failures": fails, "warnings": getattr(check, "warnings", []),
                      "since": snap["started_utc"]}, indent=1))
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("snapshot")
    for opt in ("slot", "ticket", "phase-worktree", "main-checkout", "out"):
        s.add_argument("--" + opt, required=True)
    s.add_argument("--phase", default="f16", help="the phase name: the slot branch is <phase>/<ticket>")
    s.add_argument("--other-slot", help="the other writer slot, when no writer runs in it (omit while two writers run)")
    c = sub.add_parser("check")
    c.add_argument("--snapshot", required=True)
    c.add_argument("--brief-base", required=True)
    for opt in ("watch-log", "lock-log", "ips-dir", "set"):
        c.add_argument("--" + opt)
    args = ap.parse_args(argv)
    return cmd_snapshot(args) if args.verb == "snapshot" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
