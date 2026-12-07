#!/usr/bin/env python3
"""Compare the phase-f16 worktree's src/shaders/CMake files to a commit's blobs; report the newest source mtime vs the binary's.
Usage: python3 -I blobs_eq.py COMMIT"""
import hashlib
import os
import subprocess
import sys

REPO = "/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acb8f80866a1d8b32"
WT = "/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16"
commit = sys.argv[1]
out = subprocess.run(["git", "ls-tree", "-r", commit, "--", "src", "shaders", "CMakeLists.txt", "cmake"], cwd=REPO, capture_output=True,
                     text=True, check=True).stdout
n = diff = 0
newest = 0.0
for line in out.splitlines():
    meta, path = line.split("\t", 1)
    sha = meta.split()[2]
    p = os.path.join(WT, path)
    n += 1
    try:
        data = open(p, "rb").read()
        newest = max(newest, os.stat(p).st_mtime)
    except OSError:
        diff += 1
        print("missing", path)
        continue
    h = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if h != sha:
        diff += 1
        print("differs", path)
binary = os.stat(os.path.join(WT, "build/release/phosphor")).st_mtime
import time
print(f"{n} blobs, {diff} differ | newest source {time.strftime('%H:%M:%S', time.localtime(newest))} | binary {time.strftime('%H:%M:%S', time.localtime(binary))}")
