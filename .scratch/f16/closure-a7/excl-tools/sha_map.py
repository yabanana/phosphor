#!/usr/bin/env python3
"""WP EXCL review 2: rewrite the commit SHAs of a report to their rebased twins (same subject in BASE..HEAD).

  python3 -I sha_map.py REPO REPORT [BASE]       prints the mapping, rewrites REPORT in place

A SHA that is an ancestor of BASE, or that is no commit (a build id such as a binary hash prefix), is left alone; a pre-rebase commit
without a twin of the same subject (a dropped merge) is reported and left alone.
"""
import re
import subprocess
import sys


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True).stdout.strip()


def main(argv):
    repo, report = argv[1], argv[2]
    base = argv[3] if len(argv) > 3 else "b5b1e31b"
    text = open(report).read()
    twins = {}
    for line in git(repo, "log", "--format=%h%x09%s", f"{base}..HEAD").splitlines():
        sha, subject = line.split("\t", 1)
        twins.setdefault(subject, []).append(sha)
    mapping = {}
    for sha in sorted(set(re.findall(r"\b[0-9a-f]{8}\b", text))):
        if not git(repo, "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"):
            continue
        if subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", sha, base]).returncode == 0:
            continue
        found = twins.get(git(repo, "log", "-1", "--format=%s", sha))
        mapping[sha] = found[0] if found and len(found) == 1 else None
    for old, new in mapping.items():
        print(f"{old} -> {new}")
    for old, new in mapping.items():
        if new:
            text = re.sub(rf"\b{old}\b", new, text)
    open(report, "w").write(text)
    return 0


sys.exit(main(sys.argv))
