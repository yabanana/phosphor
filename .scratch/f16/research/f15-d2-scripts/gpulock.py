#!/usr/bin/env python3
"""Run a command holding the shared Phosphor GPU verification lock (blocking wait), after no other phosphor runs."""
import fcntl, subprocess, sys, time
with open("/tmp/phosphor-gpu-verification.lock", "a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    while subprocess.run(["pgrep", "-x", "phosphor"], capture_output=True).returncode == 0:
        time.sleep(5)
    sys.exit(subprocess.run(sys.argv[1:]).returncode)
