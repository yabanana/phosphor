"""Shared helpers of the P2 CPU self-tests."""
import pathlib
import re
import shutil
import subprocess

A6 = "/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/f16-final-a6"
A5 = "/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/f16-final-a5"
REPO = "/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-a8c0c2f81221121a0"
TMP = pathlib.Path("/private/tmp/claude-501/-Users-danielsan-Documents-phosphor/1597acae-cc91-42e7-b254-a2edb4a749ce/scratchpad/p2/synth")


def expand(script, mapping):
    def one(match):
        name = match.group(1)
        if name in mapping:
            return mapping[name]
        raise KeyError(name)
    return re.sub(r"\{([^{}]+)\}", one, script)


def run(script, mapping, cwd=REPO):
    text = expand(script, mapping)
    done = subprocess.run(["zsh", "-c", text], capture_output=True, text=True, cwd=cwd)
    return done.returncode, done.stdout + done.stderr


def fresh(name):
    path = TMP / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def check(label, got, want):
    print(("ok   " if got == want else "FAIL ") + label + f" (got {got}, want {want})")
    return got == want
