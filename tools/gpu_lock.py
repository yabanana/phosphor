#!/usr/bin/env python3
"""The one lock of GPU verification: at most one process tree runs renderer work.

Module:   `hold(blocking=True)` context manager, `require_idle(job)`, `running_gpu_processes()`.
Command:  python3 -I tools/gpu_lock.py CMD ARGS...   runs CMD holding the lock (blocking wait), exit code of CMD
          (127 command not found, 126 not executable, 2 usage).

`hold()` takes a `flock` on /tmp/phosphor-gpu-verification.lock (F16_GPU_LOCK_FILE overrides the path, the same variable
tools/heavy_lock.py honours) and then waits while another GPU process runs (`GPU_PROCESS`: phosphor, soc_bench, f<N>_spike),
excluding the caller's own process tree (ancestors and descendants).
  blocking=True   waits for the lock and for the processes.
  blocking=False  raises GpuBusy at once when the file is held or such a process runs.
A second flock below a holder would never succeed, so a process whose ancestor holds the lock takes none; the wait for other GPU
processes still runs.  The ancestor says so in the environment: `tools/heavy_lock.py run --weight 2` with F16_HEAVY_LOCK_WEIGHT=2,
the command form above with PHOSPHOR_GPU_LOCK_HELD=1.

Test-only variables: F16_GPU_LOCK_PS_FILE (a file whose text replaces the `ps -axo pid=,ppid=,comm=` output) and
F16_GPU_LOCK_POLL (seconds between process checks, default 5).
"""
import contextlib
import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path

GPU_PROCESS = re.compile(r"^(phosphor|soc_bench|f\d+_spike)$")
DEFAULT_LOCK = "/tmp/phosphor-gpu-verification.lock"


class GpuBusy(RuntimeError):
    """Another process tree holds the lock or runs a GPU job."""


def held_by_ancestor():
    return os.environ.get("F16_HEAVY_LOCK_WEIGHT") == "2" or os.environ.get("PHOSPHOR_GPU_LOCK_HELD") == "1"


def _ps_text():
    override = os.environ.get("F16_GPU_LOCK_PS_FILE")
    if override:
        return Path(override).read_text()
    return subprocess.run(["ps", "-axo", "pid=,ppid=,comm="], capture_output=True, text=True).stdout


def _own_tree(rows, own):
    parent = {pid: ppid for pid, ppid, _ in rows}
    tree = {own}
    node, seen = own, set()
    while node in parent and node not in seen:  # ancestors
        seen.add(node)
        node = parent[node]
        tree.add(node)
    children = {}
    for pid, ppid, _ in rows:
        children.setdefault(ppid, []).append(pid)
    stack = [own]
    while stack:  # descendants
        for child in children.get(stack.pop(), []):
            if child not in tree:
                tree.add(child)
                stack.append(child)
    return tree


def running_gpu_processes(ps_output=None, own_pid=None):
    """`pid:name` of GPU processes outside the caller's own tree; ps_output lines are `pid ppid comm`."""
    own = os.getpid() if own_pid is None else own_pid
    rows = []
    for line in (_ps_text() if ps_output is None else ps_output).splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2].strip()))
    tree = _own_tree(rows, own)
    return [f"{pid}:{Path(comm).name}" for pid, _, comm in rows if pid not in tree and GPU_PROCESS.match(Path(comm).name)]


def require_idle(job):
    """Raise GpuBusy when another GPU process runs: before each job of a held lock, which binds only the tools that take it."""
    others = running_gpu_processes()
    if others:
        raise GpuBusy(f"refusing to start {job}: other GPU jobs are running: {', '.join(others)}")


@contextlib.contextmanager
def hold(blocking=True):
    poll = float(os.environ.get("F16_GPU_LOCK_POLL", "5"))
    handle = None
    try:
        if not held_by_ancestor():
            handle = open(os.environ.get("F16_GPU_LOCK_FILE") or DEFAULT_LOCK, "a+")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise GpuBusy("another cooperating Phosphor GPU verification owns the lock")
        while True:
            others = running_gpu_processes()
            if not others:
                break
            if not blocking:
                raise GpuBusy(f"GPU process running: {' '.join(others)}")
            time.sleep(poll)
        yield
    finally:
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


def main(argv=None):
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        print("usage: gpu_lock.py CMD [ARGS...]", file=sys.stderr)
        return 2
    with hold(blocking=True):
        try:
            code = subprocess.run(command, env={**os.environ, "PHOSPHOR_GPU_LOCK_HELD": "1"}).returncode
        except FileNotFoundError:
            print(f"gpu_lock: command not found: {command[0]}", file=sys.stderr)
            return 127
        except PermissionError:
            print(f"gpu_lock: not executable: {command[0]}", file=sys.stderr)
            return 126
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    raise SystemExit(main())
