#!/usr/bin/env python3
"""Run every command of a JSON list file ([[argv...], ...]) serially; each command's stdout+stderr goes to <log dir>/<index>.log.
Creates the parent folder of every --capture / --capture-linear / --report / --dump-graph value first.  Prints one line per command with
its exit status and the EXIT line of the app.  Usage: run_cmds.py COMMANDS.json LOGDIR"""
import json
import pathlib
import subprocess
import sys

cmds = json.loads(pathlib.Path(sys.argv[1]).read_text())
logs = pathlib.Path(sys.argv[2])
logs.mkdir(parents=True, exist_ok=True)
bad = 0
for i, argv in enumerate(cmds):
    for flag in ("--capture", "--capture-linear", "--report", "--dump-graph"):
        if flag in argv:
            pathlib.Path(argv[argv.index(flag) + 1]).parent.mkdir(parents=True, exist_ok=True)
    log = logs / f"{i:03d}.log"
    with log.open("w") as out:
        out.write(" ".join(argv) + "\n")
        out.flush()
        rc = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, timeout=600).returncode
    text = log.read_text(errors="replace")
    exits = [l for l in text.splitlines() if l.startswith("EXIT ")]
    status = f"rc={rc} {exits[-1] if exits else 'no EXIT line'}"
    if rc != 0:
        bad += 1
    print(f"{i:03d} {status} {' '.join(argv[-4:])}", flush=True)
print(f"DONE commands={len(cmds)} nonzero={bad}")
sys.exit(1 if bad else 0)
