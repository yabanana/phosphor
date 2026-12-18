#!/usr/bin/env python3
"""Run one timing command only in a quiet window and record whether it stayed quiet.

usage: quietgate.py --tag OUT.quiet.json [--max-load 4] [--settle 30] [--timeout 5400] [--allow COMM[,COMM]] -- cmd...
--allow: processes with these names do not block the start, but are still recorded (the run is then marked disturbed).
Waits until the 1-min load average is below --max-load and no compiler/builder process
(clang, metal, ninja, cmake, swift-frontend, ld, mitsuba/python renders above 50 % CPU) has
been seen for --settle seconds; then runs cmd while sampling every 2 s. Writes a JSON record
with load before/after/max and the busy processes seen; exit 75 if the window never came.
"""
import json, os, subprocess, sys, time

BUSY = ("clang", "metal", "ninja", "cmake", "swift-frontend", "ld", "air-lld", "metallib", "metal-tt")


ALLOW = set()


def busy_procs(gate=False):
    out = subprocess.run(["ps", "-Ao", "pcpu=,comm="], capture_output=True, text=True).stdout
    hits = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        cpu, comm = float(parts[0]), os.path.basename(parts[1])
        if comm in ("phosphor",):
            continue
        if any(comm.startswith(b) for b in BUSY) or cpu > 50.0:
            if gate and comm in ALLOW and not any(comm.startswith(b) for b in BUSY):
                continue
            hits.append(f"{comm}:{cpu:.0f}")
    return hits


def main():
    a = sys.argv[1:]
    sep = a.index("--")
    opts, cmd = a[:sep], a[sep + 1:]
    o = {"--max-load": "4", "--settle": "30", "--timeout": "5400", "--tag": None, "--allow": ""}
    for i in range(0, len(opts), 2):
        o[opts[i]] = opts[i + 1]
    maxload, settle, timeout = float(o["--max-load"]), float(o["--settle"]), float(o["--timeout"])
    ALLOW.update(x for x in o["--allow"].split(",") if x)
    t0 = time.time(); quiet_since = None
    while True:
        load = os.getloadavg()[0]; b = busy_procs(gate=True)
        if load < maxload and not b:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= settle:
                break
        else:
            quiet_since = None
        if time.time() - t0 > timeout:
            rec = {"cmd": cmd, "ran": False, "reason": "no quiet window", "load": load, "busy": b}
            if o["--tag"]:
                json.dump(rec, open(o["--tag"], "w"), indent=1)
            sys.exit(75)
        time.sleep(2)
    rec = {"cmd": cmd, "ran": True, "waited_s": round(time.time() - t0), "load_before": os.getloadavg()[0]}
    p = subprocess.Popen(cmd)
    lmax, seen = 0.0, set()
    while p.poll() is None:
        lmax = max(lmax, os.getloadavg()[0]); seen.update(busy_procs())
        time.sleep(2)
    rec.update({"exit": p.returncode, "load_after": os.getloadavg()[0], "load_max": lmax, "busy_seen": sorted(seen),
                "disturbed": bool(seen) or lmax > maxload * 1.5})
    if o["--tag"]:
        json.dump(rec, open(o["--tag"], "w"), indent=1)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
