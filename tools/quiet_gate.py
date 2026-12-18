#!/usr/bin/env python3
"""Run one timing command only in a quiet window and record whether it stayed quiet (F16 01a; the F15 `quietgate.py`).

usage: quiet_gate.py --tag OUT.json [--max-load 4] [--settle 30] [--timeout 5400] [--allow COMM[,COMM]] [--require-quiet] -- cmd...

Waits until the 1-min load average is below --max-load and no process named in BUSY (compilers, builders) or above 50 % CPU has been
seen for --settle seconds (sampling every --interval, default 2 s); then runs cmd while sampling.  Writes a JSON record (load
before / after / max, the busy processes seen, `disturbed`) to --tag (its folder is created, also on the exit-75 path).
--allow: processes with these names do not block the start, but are still recorded (the run is then marked disturbed).
disturbed = any busy process seen during the run, or the load maximum above 1.5 x --max-load.
Exit: the command's exit code; with --require-quiet and the code 0, 7 when the run was disturbed; 75 when no quiet window came;
2 usage.

Module: busy_procs(), wait_quiet(), watch(process), Window (a sampling thread for windows that span several processes).
Attribution (F16 closure round, 24.22.a8): a window that knows when its renderer runs (`Window.run_started()` / `run_finished()`)
records `busy_during_runs` (busy processes sampled while a renderer ran, or within GRACE_SAMPLES samples after it: `ps` reports a
decaying average) and `busy_between_runs`.  `disturbed` is NEVER relaxed by it: a busy machine voids the window whoever caused the
load; `attribution(record)` only says which of the two it was, so a self-inflicted load (a windowed rig presenting to the compositor)
is told apart from an external one.
Test-only variable F16_QUIET_GATE_PS_FILE: a file whose text replaces the `ps -Ao pcpu=,comm=` output.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

BUSY = ("clang", "metal", "ninja", "cmake", "swift-frontend", "ld", "air-lld", "metallib", "metal-tt")
COMPOSITOR = ("WindowServer",)  # names whose load a presenting rig can cause
GRACE_SAMPLES = 2  # samples after a renderer run that still count as "during" it (ps pcpu is a decaying average)


def _ps_text():
    override = os.environ.get("F16_QUIET_GATE_PS_FILE")
    if override:
        return Path(override).read_text()
    return subprocess.run(["ps", "-Ao", "pcpu=,comm="], capture_output=True, text=True).stdout


def busy_procs(gate=False, allow=(), ps_output=None):
    """`comm:cpu` of busy processes: a name in BUSY or above 50 % CPU; `phosphor` itself is never counted.  At the gate
    (start of the wait) a process named in `allow` does not count unless it is a builder."""
    hits = []
    for line in (_ps_text() if ps_output is None else ps_output).splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        try:
            cpu = float(parts[0])
        except ValueError:
            continue
        comm = os.path.basename(parts[1])
        if comm == "phosphor":
            continue
        builder = any(comm.startswith(b) for b in BUSY)
        if builder or cpu > 50.0:
            if gate and comm in allow and not builder:
                continue
            hits.append(f"{comm}:{cpu:.0f}")
    return hits


def wait_quiet(max_load=4.0, settle=30.0, timeout=5400.0, allow=(), interval=2.0, load_fn=None, busy_fn=None, report=None):
    """Block until the machine has been quiet for `settle` seconds.  Returns {"waited_s", "load_before"}, or None when no window
    came within `timeout` (`report`, when given, receives the last load and busy list)."""
    allow = set(allow)
    load_fn = load_fn or (lambda: os.getloadavg()[0])
    busy_fn = busy_fn or (lambda: busy_procs(gate=True, allow=allow))
    start = time.time()
    quiet_since = None
    while True:
        load, hits = load_fn(), busy_fn()
        if load < max_load and not hits:
            if quiet_since is None:
                quiet_since = time.time()
            if time.time() - quiet_since >= settle:
                return {"waited_s": round(time.time() - start), "load_before": load}
        else:
            quiet_since = None
        if time.time() - start > timeout:
            if report is not None:
                report.update({"load": load, "busy": hits})
            return None
        time.sleep(interval)


class Window:
    """Samples load and busy processes in a thread until stop(); the record fields of a run window."""

    def __init__(self, max_load=4.0, interval=2.0):
        self.max_load, self.interval = max_load, interval
        self.load_max, self.seen = 0.0, set()
        self.seen_during, self.seen_between = set(), set()
        self._active, self._grace = False, 0
        self._guard = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def run_started(self):
        """The caller starts a renderer process: busy samples from now on are attributed to it."""
        with self._guard:
            self._active, self._grace = True, 0

    def run_finished(self):
        with self._guard:
            self._active, self._grace = False, GRACE_SAMPLES

    def _sample(self):
        self.load_max = max(self.load_max, os.getloadavg()[0])
        hits = busy_procs()
        with self._guard:
            during = self._active or self._grace > 0
            if not self._active and self._grace > 0:
                self._grace -= 1
        self.seen.update(hits)
        (self.seen_during if during else self.seen_between).update(hits)

    def _loop(self):
        while True:
            self._sample()
            if self._stop.wait(self.interval):
                return

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._sample()
        return {"load_after": os.getloadavg()[0], "load_max": self.load_max, "busy_seen": sorted(self.seen),
                "busy_during_runs": sorted(self.seen_during), "busy_between_runs": sorted(self.seen_between),
                "disturbed": bool(self.seen) or self.load_max > self.max_load * 1.5}


def attribution(record):
    """One sentence on who caused the busy processes of a window record, or None when it has none or no attribution fields.
    Never changes `disturbed`: it tells a load seen only while the window's own renderer ran (self-inflicted) from one seen
    between the runs (external)."""
    during, between = record.get("busy_during_runs"), record.get("busy_between_runs")
    if not record.get("busy_seen") or during is None or between is None:
        return None
    names = lambda items: sorted({item.rsplit(":", 1)[0] for item in items})  # noqa: E731
    external = names(between)
    only_during = sorted(set(names(during)) - set(external))
    parts = []
    compositor = [name for name in only_during if name in COMPOSITOR]
    other = [name for name in only_during if name not in COMPOSITOR]
    if compositor:
        parts.append(f"{', '.join(compositor)} busy only while a renderer of this window ran (load caused by the measured process: "
                     "a windowed rig presenting to the compositor; run it with --offscreen)")
    if other:
        parts.append(f"{', '.join(other)} busy only while a renderer of this window ran (the renderer's own side effect or an external "
                     "job that coincided with the runs; the window stays void, repeat it)")
    if external:
        parts.append(f"{', '.join(external)} busy between the runs (external load)")
    return "; ".join(parts) if parts else None


def watch(process, max_load=4.0, interval=2.0):
    """Sample while `process` (a Popen) runs; returns the window fields (load_after, load_max, busy_seen, disturbed)."""
    window = Window(max_load, interval).start()
    window.run_started()
    process.wait()
    window.run_finished()
    return window.stop()


def write_record(tag, record):
    if tag:
        path = Path(tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" not in args or not args[args.index("--") + 1:]:
        print("usage: quiet_gate.py --tag OUT.json [--max-load N] [--settle S] [--timeout S] [--allow COMM[,COMM]] "
              "[--require-quiet] -- cmd...", file=sys.stderr)
        return 2
    cut = args.index("--")
    opts, command = args[:cut], args[cut + 1:]
    parser = argparse.ArgumentParser(prog="quiet_gate.py", description="run a command in a quiet window")
    parser.add_argument("--tag")
    parser.add_argument("--max-load", type=float, default=4.0)
    parser.add_argument("--settle", type=float, default=30.0)
    parser.add_argument("--timeout", type=float, default=5400.0)
    parser.add_argument("--interval", type=float, default=2.0, help="sampling period in seconds")
    parser.add_argument("--allow", default="")
    parser.add_argument("--require-quiet", action="store_true", help="exit 7 when the run was disturbed (the command's own failure wins)")
    options = parser.parse_args(opts)
    allow = {x for x in options.allow.split(",") if x}
    report = {}
    window = wait_quiet(options.max_load, options.settle, options.timeout, allow, options.interval, report=report)
    if window is None:
        write_record(options.tag, {"cmd": command, "ran": False, "reason": "no quiet window", "load": report.get("load"),
                                   "busy": report.get("busy")})
        return 75
    record = {"cmd": command, "ran": True, "waited_s": window["waited_s"], "load_before": window["load_before"]}
    sampler = Window(options.max_load, options.interval).start()
    sampler.run_started()
    try:
        code = subprocess.run(command).returncode
    except OSError as problem:
        print(f"quiet_gate: cannot run {command[0]}: {problem}", file=sys.stderr)
        code = 127
    sampler.run_finished()
    record["exit"] = code
    record.update(sampler.stop())
    write_record(options.tag, record)
    if code != 0:
        return 128 - code if code < 0 else code
    return 7 if options.require_quiet and record["disturbed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
