#!/usr/bin/env python3
"""Weighted semaphore (two slots) for heavy machine work (F16 b0-spec 4.1).

weight 1 = one build; weight 2 = a GPU correctness run or a timing window (both slots).
A weight-2 holder also holds the GPU verification lock so older GPU tools see the GPU busy.

Deadlock freedom: slots are always taken in one global order (slot0 then slot1) by polling
with non-blocking flock; a weight-1 request never waits while holding anything; a holder never
acquires again.  A weight-2 request publishes a "pending" marker (a flock'd file) so new weight-1
requests wait behind it.  All locks are flock(2): the kernel drops them when the process dies.

  heavy_lock.py run --weight {1,2} --holder NAME [--try] [--timeout S] [--dir D] [--gpu-lock F] -- CMD...
  heavy_lock.py status [--dir D]
Exit codes: child's exit code; 4 = busy (--try, or --timeout expired); 2 = usage; 127 = command not found.
"""
import argparse
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

DEFAULT_DIR = "/tmp/phosphor-heavy-lock"
DEFAULT_GPU_LOCK = "/tmp/phosphor-gpu-verification.lock"
EXIT_BUSY = 4
NSLOTS = 2


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def lock_dir(arg):
    d = arg or os.environ.get("F16_HEAVY_LOCK_DIR") or DEFAULT_DIR
    for sub in ("", "holders", "pending"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def poll_interval():
    return float(os.environ.get("F16_HEAVY_LOCK_POLL", "0.05"))


def try_flock(fd, shared=False):
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def open_lockfile(path):
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o666)


def live_pending(d):
    """Pending markers whose owner is alive (flock held by another process)."""
    out = []
    pdir = os.path.join(d, "pending")
    for name in os.listdir(pdir):
        path = os.path.join(pdir, name)
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            if try_flock(fd, shared=True):
                # stale marker (owner died); remove it unless it is brand new (owner may be mid-create)
                if time.time() - os.fstat(fd).st_mtime > 5:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                continue
            try:
                # read through the fd already open: the owner may unlink its marker (acquired) right after the lock test,
                # and reopening by name then raised FileNotFoundError out of `status` (residue W10-R2)
                data = json.loads(os.pread(fd, 65536, 0) or b"{}")
            except ValueError:
                data = {}
            if not isinstance(data, dict):
                data = {}
            data.setdefault("pid", int(name.split(".")[0]) if name.split(".")[0].isdigit() else None)
            out.append(data)
        finally:
            os.close(fd)
    return out


class Acquire:
    """Holds the fds of an acquisition; context manager releases in reverse order."""

    def __init__(self, d, weight, holder, gpu_lock, timeout, try_only):
        self.d, self.weight, self.holder = d, weight, holder
        self.gpu_lock, self.timeout, self.try_only = gpu_lock, timeout, try_only
        self.fds = []          # slot fds
        self.gpu_fd = None
        self.state_fd = None
        self.state_path = None
        self.pending_fd = None
        self.pending_path = None
        self.slots = []
        self.deadline = None if timeout is None else time.monotonic() + timeout

    # -- helpers
    def _expired(self):
        return self.deadline is not None and time.monotonic() >= self.deadline

    def _wait(self):
        """Sleep one poll; False if the deadline passed or --try."""
        if self.try_only or self._expired():
            return False
        time.sleep(poll_interval())
        return True

    def _take_slot(self, i, blocking):
        fd = open_lockfile(os.path.join(self.d, "slot%d.lock" % i))
        while True:
            if try_flock(fd):
                self.fds.append(fd)
                self.slots.append(i)
                return True
            if not blocking or not self._wait():
                os.close(fd)
                return False

    def _publish_pending(self):
        self.pending_path = os.path.join(self.d, "pending", "%d.json" % os.getpid())
        self.pending_fd = open_lockfile(self.pending_path)
        fcntl.flock(self.pending_fd, fcntl.LOCK_EX)
        os.ftruncate(self.pending_fd, 0)
        os.write(self.pending_fd, json.dumps({"pid": os.getpid(), "holder": self.holder,
                                              "since_utc": utc_now()}).encode())

    def _publish_state(self, child_pid=None):
        if self.state_fd is None:
            self.state_path = os.path.join(self.d, "holders", "w%d-%d.json" % (self.weight, os.getpid()))
            self.state_fd = open_lockfile(self.state_path)
            fcntl.flock(self.state_fd, fcntl.LOCK_EX)
        data = json.dumps({"holder": self.holder, "weight": self.weight, "runner_pid": os.getpid(),
                           "child_pid": child_pid, "slots": self.slots,
                           "acquired_utc": self.acquired_utc}).encode()
        os.pwrite(self.state_fd, data, 0)
        os.ftruncate(self.state_fd, len(data))

    # -- acquisition
    def acquire(self):
        broken = os.environ.get("F16_HEAVY_LOCK_TEST_BROKEN_ORDER") == "1"   # test-only negative control
        test_delay = float(os.environ.get("F16_HEAVY_LOCK_TEST_DELAY", "0"))
        if self.weight == 1:
            while True:
                if not live_pending(self.d):
                    for i in range(NSLOTS):
                        if self._take_slot(i, blocking=False):
                            return self._finish()
                if not self._wait():
                    return False
        # weight 2: pending marker, then slot0, slot1, GPU lock (global order)
        if not self.try_only:
            self._publish_pending()
        order = list(range(NSLOTS))
        if broken:
            order.reverse()
        for n, i in enumerate(order):
            if not self._take_slot(i, blocking=not self.try_only):
                return False
            if n == 0 and test_delay:
                time.sleep(test_delay)
        self.gpu_fd = os.open(self.gpu_lock, os.O_RDWR | os.O_CREAT, 0o666)
        while not try_flock(self.gpu_fd):
            if not self._wait():
                return False
        return self._finish()

    def _finish(self):
        self.acquired_utc = utc_now()
        if self.pending_fd is not None:
            self._drop_pending()
        self._publish_state()
        return True

    def _drop_pending(self):
        try:
            os.unlink(self.pending_path)
        except OSError:
            pass
        os.close(self.pending_fd)
        self.pending_fd = None

    def release(self):
        if self.pending_fd is not None:
            self._drop_pending()
        if self.state_fd is not None:
            try:
                os.unlink(self.state_path)
            except OSError:
                pass
            os.close(self.state_fd)
            self.state_fd = None
        for fd in ([self.gpu_fd] if self.gpu_fd is not None else []) + list(reversed(self.fds)):
            os.close(fd)
        self.fds, self.slots, self.gpu_fd = [], [], None


def log_event(d, record):
    line = (json.dumps(record, sort_keys=True) + "\n").encode()
    fd = os.open(os.path.join(d, "log.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def cmd_run(args):
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print("heavy_lock: no command", file=sys.stderr)
        return 2
    d = lock_dir(args.dir)
    gpu_lock = args.gpu_lock or os.environ.get("F16_GPU_LOCK_FILE") or DEFAULT_GPU_LOCK
    acq = Acquire(d, args.weight, args.holder, gpu_lock, args.timeout, args.try_)
    child = None

    def forward(signum, _frame):
        if child is not None and child.poll() is None:
            child.send_signal(signum)
        else:
            raise SystemExit(128 + signum)

    try:
        if not acq.acquire():
            acq.release()
            print("heavy_lock: busy (weight %d, holder %s)" % (args.weight, args.holder), file=sys.stderr)
            return EXIT_BUSY
        env = dict(os.environ, F16_HEAVY_LOCK_HOLDER=args.holder,
                   F16_HEAVY_LOCK_ACQUIRED_UTC=acq.acquired_utc, F16_HEAVY_LOCK_WEIGHT=str(args.weight))
        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        base = {"holder": args.holder, "weight": args.weight, "runner_pid": os.getpid(),
                "cmd": cmd, "acquired_utc": acq.acquired_utc}
        try:
            child = subprocess.Popen(cmd, env=env)
        except OSError as e:
            print("heavy_lock: %s: %s" % (cmd[0], e), file=sys.stderr)
            log_event(d, dict(base, event="released", pid=None, released_utc=utc_now(), exit=127))
            return 127
        acq._publish_state(child.pid)
        log_event(d, dict(base, event="acquired", pid=child.pid))
        rc = child.wait()
        code = 128 - rc if rc < 0 else rc
        log_event(d, dict(base, event="released", pid=child.pid, released_utc=utc_now(), exit=code))
        return code
    finally:
        acq.release()


def status(d):
    d = lock_dir(d)
    holders = []
    hdir = os.path.join(d, "holders")
    for name in sorted(os.listdir(hdir)):
        path = os.path.join(hdir, name)
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            if try_flock(fd, shared=True):
                continue                      # owner gone
            rec = {}
            for _ in range(5):                # the owner may be between creating and writing the file
                raw = os.pread(fd, 65536, 0)
                try:
                    rec = json.loads(raw or b"{}")
                except ValueError:
                    rec = {}
                if rec:
                    break
                time.sleep(0.01)
            if not rec:                       # still mid-write: derive what the file name says, keep every key present
                w, _, pid = name[:-5].partition("-")
                rec = {"holder": None, "weight": int(w[1:]), "runner_pid": int(pid), "child_pid": None,
                       "slots": None, "acquired_utc": None, "publishing": True}
            holders.append(rec)
        finally:
            os.close(fd)
    return {"dir": d, "holders": holders, "pending": live_pending(d),
            "slots_used": sum(h.get("weight", 1) for h in holders), "slots_total": NSLOTS}


def weight2_runner_pids(d):
    return [h["runner_pid"] for h in status(d)["holders"] if h.get("weight") == 2 and "runner_pid" in h]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    r = sub.add_parser("run")
    r.add_argument("--weight", type=int, choices=(1, 2), required=True)
    r.add_argument("--holder", required=True)
    r.add_argument("--try", dest="try_", action="store_true")
    r.add_argument("--timeout", type=float)
    r.add_argument("--dir")
    r.add_argument("--gpu-lock")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("status")
    s.add_argument("--dir")
    args = ap.parse_args(argv)
    if args.verb == "status":
        print(json.dumps(status(args.dir), indent=2))
        return 0
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
