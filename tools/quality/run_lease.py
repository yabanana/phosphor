"""Keep a ticket reserved while its runner or any process in the job group is alive."""
from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import os
from pathlib import Path
import subprocess
import sys

_ACTIVE = ContextVar("quality_lease", default=None)


def check_group(stream):
    stream.seek(0)
    value = stream.read().strip()
    if not value:
        return
    if not value.isdecimal() or int(value) <= 1:
        raise ValueError("Invalid runner group record")
    try:
        os.killpg(int(value), 0)  # Existence only. Never terminate a check during recovery.
    except ProcessLookupError:
        stream.truncate(0)
        return
    raise ValueError("The previous check still has live subprocesses")


@contextmanager
def hold(path):
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Check still running. Leave its reservation intact.") from exc
        check_group(stream)
        token = _ACTIVE.set(stream)
        try:
            yield
        finally:
            _ACTIVE.reset(token)


def run(command, **kwargs):
    stream = _ACTIVE.get()
    if stream is None:
        return subprocess.run(command, **kwargs)
    check_group(stream)
    fd = stream.fileno()
    # Record the group from inside the child, before it can start a grandchild.
    prefix = [sys.executable, "-IB", str(Path(__file__).resolve()), str(fd)]
    result = subprocess.run([*prefix, *command], pass_fds=(fd,), start_new_session=True, **kwargs)
    check_group(stream)
    return result


if __name__ == "__main__":
    lease = int(sys.argv[1])
    os.ftruncate(lease, 0)
    os.write(lease, str(os.getpgrp()).encode("ascii"))
    os.set_inheritable(lease, True)
    os.execvp(sys.argv[2], sys.argv[2:])
