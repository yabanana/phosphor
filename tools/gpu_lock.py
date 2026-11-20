#!/usr/bin/env python3
"""The shared Phosphor GPU verification lock (F16 01a; the F15 `gpulock.py` extended).

Module:   `hold(blocking=True)` context manager, `busy()` query, `running_gpu_processes()`.
Command:  python3 -I tools/gpu_lock.py CMD ARGS...   runs CMD holding the lock (blocking wait), exit code of CMD
          (127 command not found, 126 not executable, 2 usage).

`hold()` takes a `flock` on /tmp/phosphor-gpu-verification.lock (F16_GPU_LOCK_FILE overrides the path, the same variable
tools/heavy_lock.py honours) and then waits while another GPU process runs (`GPU_PROCESS` of tools/f15_check.py: phosphor,
soc_bench, f<N>_spike), excluding the caller's own process tree (ancestors and descendants).
  blocking=True   waits for the lock and for the processes.
  blocking=False  raises GpuBusy at once when the file is held or such a process runs.
Exception: with F16_HEAVY_LOCK_WEIGHT=2 in the environment (exported by `tools/heavy_lock.py run --weight 2` to its child, which
already holds that lock file) no flock is taken; the wait for other GPU processes still runs.

Test-only variables: F16_GPU_LOCK_PS_FILE (a file whose text replaces the `ps -axo pid=,ppid=,comm=` output) and
F16_GPU_LOCK_POLL (seconds between process checks, default 5).
"""
import contextlib
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f15_check  # noqa: E402

GpuBusy = f15_check.GpuBusy
GPU_PROCESS = f15_check.GPU_PROCESS
DEFAULT_LOCK = "/tmp/phosphor-gpu-verification.lock"


def lock_path():
    return os.environ.get("F16_GPU_LOCK_FILE") or DEFAULT_LOCK


def under_heavy_lock():
    return os.environ.get("F16_HEAVY_LOCK_WEIGHT") == "2"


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


def busy():
    """Reasons the GPU is not free right now (empty list = free): the lock file is held and/or GPU processes run."""
    reasons = []
    if not under_heavy_lock():
        with open(lock_path(), "a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)
            except BlockingIOError:
                reasons.append("lock held")
    reasons += running_gpu_processes()
    return reasons


@contextlib.contextmanager
def hold(blocking=True, poll=None):
    poll = float(os.environ.get("F16_GPU_LOCK_POLL", "5")) if poll is None else poll
    handle = None
    try:
        if not under_heavy_lock():
            handle = open(lock_path(), "a+")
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
            code = subprocess.run(command).returncode
        except FileNotFoundError:
            print(f"gpu_lock: command not found: {command[0]}", file=sys.stderr)
            return 127
        except PermissionError:
            print(f"gpu_lock: not executable: {command[0]}", file=sys.stderr)
            return 126
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    raise SystemExit(main())
