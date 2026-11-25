#!/usr/bin/env python3
"""GPU-process watch (F16 b0-spec 3.4): record every GPU process not started under a weight-2 heavy lock.

  gpu_process_watch.py start --out FILE [--interval 0.25] [--set FILE] [--lock-dir D]
  gpu_process_watch.py stop  --out FILE
  gpu_process_watch.py report --since UTC --until UTC FILE      (exit 1 if any offender)

FILE is JSON lines: {"kind":"heartbeat","seen_utc":..} every few polls and
{"kind":"offender","seen_utc","pid","ppid","lstart","comm","args","chain"} once per process.
Polls `ps -axo pid=,ppid=,lstart=,comm=,args=`.  A process is exempt when the PID of a live weight-2
heavy-lock runner is among its ancestors.  `comm` is the first word after lstart and macOS truncates it
(about 16 characters), so argv[0] is matched too; a `comm` containing spaces would be split.
"""
import argparse
import datetime
import fnmatch
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SET = os.path.join(HERE, "f16_gpu_process_set.json")
HEARTBEAT_EVERY = 5.0


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(text):
    return datetime.datetime.strptime(text.replace("Z", ""), "%Y-%m-%dT%H:%M:%S" + (".%f" if "." in text else "")
                                      ).replace(tzinfo=datetime.timezone.utc)


def load_set(path=None):
    with open(path or DEFAULT_SET) as f:
        return json.load(f)


def _glob_any(name, patterns):
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def binary_name_matches(name, gset):
    return name in gset.get("binaries", []) or _glob_any(name, gset.get("binary_globs", []))


def match_process(comm, args, gset):
    """Return a description string if the process is a GPU process, else None."""
    # macOS truncates `comm` (about 16 characters): take the name from argv[0] as well.
    words = args.split()
    names = {os.path.basename(comm)}
    if words:
        names.add(os.path.basename(words[0]))
    for base in sorted(names):
        if binary_name_matches(base, gset):
            return "binary:" + base
    interp = any(b in gset.get("interpreters", []) or _glob_any(b, gset.get("interpreter_globs", []))
                 for b in names)
    if not interp:
        return None
    toks = args.split()[1:1 + gset.get("max_script_arg_position", 6)]
    for tok in toks:
        name = os.path.basename(tok)
        if _glob_any(name, gset.get("exclude_script_globs", [])):
            continue
        for entry in gset.get("scripts", []):
            if "name" in entry and name != entry["name"]:
                continue
            if "glob" in entry and not fnmatch.fnmatchcase(name, entry["glob"]):
                continue
            if "args_regex" in entry and not re.search(entry["args_regex"], args):
                continue
            return "script:" + name
    return None


def ips_name_matches(filename, gset):
    """GPU-process crash/diagnostic report by file name `<proc>-YYYY-MM-DD-HHMMSS.ips`."""
    m = re.match(r"^(.*?)[-_]\d{4}-\d{2}-\d{2}-\d{6}.*\.ips$", filename)
    return bool(m) and binary_name_matches(m.group(1), gset)


def parse_ps(text):
    procs = []
    for line in text.splitlines():
        parts = line.split(None, 7)
        if len(parts) < 8:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        lstart = " ".join(parts[2:7])
        pieces = parts[7].split(None, 1)
        comm = pieces[0]
        args = pieces[1] if len(pieces) > 1 else ""
        procs.append({"pid": pid, "ppid": ppid, "lstart": lstart, "comm": comm, "args": args})
    return procs


def ps_snapshot():
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,lstart=,comm=,args="], capture_output=True, text=True)
    return parse_ps(out.stdout)


def chain_of(pid, by_pid):
    chain, seen = [], set()
    while pid in by_pid and pid not in seen and pid > 0:
        seen.add(pid)
        chain.append(pid)
        pid = by_pid[pid]["ppid"]
    return chain


def load_heavy_lock():
    spec = importlib.util.spec_from_file_location("heavy_lock", os.path.join(HERE, "heavy_lock.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scan_once(gset, exempt_pids, own_pid):
    procs = ps_snapshot()
    by_pid = {p["pid"]: p for p in procs}
    found = []
    for p in procs:
        if p["pid"] == own_pid:
            continue
        why = match_process(p["comm"], p["args"], gset)
        if not why:
            continue
        chain = chain_of(p["pid"], by_pid)
        if exempt_pids and set(chain[1:]) & set(exempt_pids):
            continue
        found.append(dict(p, match=why, chain=chain))
    return found


def append(path, record):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
    try:
        os.write(fd, (json.dumps(record, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def read_exempt(hl, lock_dir):
    """The PIDs of the live weight-2 heavy-lock runners (empty when the lock directory is missing or unreadable)."""
    try:
        return hl.weight2_runner_pids(lock_dir) if os.path.isdir(lock_dir) else []
    except OSError:
        return []


def confirm_offenders(candidates, read_late_exempt):
    """Drop the candidates whose runner took the weight-2 lock between this poll's lock read and its `ps`.

    The loop reads the exempt runners first and scans the processes second; a runner that acquires the lock and starts
    its child in between shows the child in `ps` without its runner in the first read (measured: 1 run in 3 of the
    weight-2 test at load 11).  A runner holds the lock for its child's whole life, so a second lock read AFTER `ps`
    contains it; the candidates are re-judged against that read (only when there are candidates: no cost otherwise).
    A child that starts and exits, with its runner released, entirely between the two reads is still recorded."""
    candidates = list(candidates)
    if not candidates:
        return candidates
    late = set(read_late_exempt())
    return [p for p in candidates if not late.intersection(p.get("chain", ()))]


def watch_loop(out, interval, set_path, lock_dir):
    gset = load_set(set_path)
    hl = load_heavy_lock()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    seen = set()
    last_beat = 0.0
    me = os.getpid()
    test_delay = float(os.environ.get("F16_GPU_WATCH_TEST_DELAY", "0"))   # test-only: widens the window between the two reads
    while not stop:
        now = time.monotonic()
        if now - last_beat >= HEARTBEAT_EVERY:
            append(out, {"kind": "heartbeat", "seen_utc": utc_now(), "pid": me})
            last_beat = now
        exempt = read_exempt(hl, lock_dir)
        if test_delay:
            time.sleep(test_delay)
        for p in confirm_offenders(scan_once(gset, exempt, me), lambda: read_exempt(hl, lock_dir)):
            key = (p["pid"], p["lstart"])
            if key in seen:
                continue
            seen.add(key)
            append(out, dict(p, kind="offender", seen_utc=utc_now()))
        t_end = time.monotonic() + interval
        while not stop and time.monotonic() < t_end:
            time.sleep(min(0.05, interval))
    append(out, {"kind": "heartbeat", "seen_utc": utc_now(), "pid": me, "stopped": True})
    return 0


def read_records(path):
    recs = []
    if not os.path.exists(path):
        return recs
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    pass
    return recs


def offenders_between(path, since, until):
    lo, hi = parse_utc(since), parse_utc(until)
    return [r for r in read_records(path) if r.get("kind") == "offender" and lo <= parse_utc(r["seen_utc"]) <= hi]


def coverage_failure(path, since, until, slack=30.0):
    """None if heartbeats show the watch ran over [since, until]; else a description."""
    beats = [parse_utc(r["seen_utc"]) for r in read_records(path) if r.get("kind") == "heartbeat"]
    if not beats:
        return "no heartbeat in the watch log (watch not running?)"
    lo, hi = parse_utc(since), parse_utc(until)
    if min(beats) > lo + datetime.timedelta(seconds=slack):
        return "watch started after the interval began (first heartbeat %s)" % min(beats).isoformat()
    if max(beats) < hi - datetime.timedelta(seconds=slack):
        return "watch stopped before the interval ended (last heartbeat %s)" % max(beats).isoformat()
    return None


def pidfile(out):
    return out + ".pid"


def cmd_start(args):
    out = os.path.abspath(args.out)
    pf = pidfile(out)
    if os.path.exists(pf):
        try:
            os.kill(int(open(pf).read()), 0)
            print("gpu_process_watch: already running (pid file %s)" % pf, file=sys.stderr)
            return 3
        except (OSError, ValueError):
            pass
    lock_dir = args.lock_dir or os.environ.get("F16_HEAVY_LOCK_DIR") or "/tmp/phosphor-heavy-lock"
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "_loop", "--out", out, "--interval", str(args.interval),
           "--lock-dir", lock_dir]
    if args.set:
        cmd += ["--set", os.path.abspath(args.set)]
    p = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    with open(pf, "w") as f:
        f.write(str(p.pid))
    for _ in range(100):                      # wait for the first heartbeat
        if any(r.get("kind") == "heartbeat" for r in read_records(out)):
            break
        if p.poll() is not None:
            print("gpu_process_watch: loop exited early", file=sys.stderr)
            return 1
        time.sleep(0.05)
    print("gpu_process_watch: started pid %d, log %s" % (p.pid, out))
    return 0


def cmd_stop(args):
    out = os.path.abspath(args.out)
    pf = pidfile(out)
    try:
        pid = int(open(pf).read())
    except (OSError, ValueError):
        print("gpu_process_watch: not running", file=sys.stderr)
        return 1
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(200):
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(0.05)
    try:
        os.unlink(pf)
    except OSError:
        pass
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    for name in ("start", "_loop"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--interval", type=float, default=0.25)  # review B0: short GPU runs (a 3-frame phosphor run lasts ~2 s)
        s.add_argument("--set")
        s.add_argument("--lock-dir")
    st = sub.add_parser("stop")
    st.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--since", required=True)
    r.add_argument("--until", required=True)
    r.add_argument("file")
    args = ap.parse_args(argv)
    if args.verb == "start":
        return cmd_start(args)
    if args.verb == "_loop":
        return watch_loop(args.out, args.interval, args.set, args.lock_dir)
    if args.verb == "stop":
        return cmd_stop(args)
    offs = offenders_between(args.file, args.since, args.until)
    print(json.dumps(offs, indent=1))
    return 1 if offs else 0


if __name__ == "__main__":
    sys.exit(main())
