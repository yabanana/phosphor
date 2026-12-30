#!/usr/bin/env python3
"""F17 ticket 01: sha256 manifest of the frozen identity baselines.

  write  --base DIR --manifest FILE --commit SHA PATH...   list files/folders under DIR, write FILE + MANIFEST.sha256
  verify --base DIR --manifest FILE [--flip-bit]           check the files against the manifest (exit 0 only if intact)
  diff   LEFT RIGHT --suffix SUFFIX                        compare by sha256 the files with SUFFIX of two folders

Standard library only; exit 2 for a usage error.
"""
import argparse
import hashlib
import json
import os
import posixpath
import sys
from pathlib import Path

SCHEMA = "phos.f17-baseline.v1"
SHA_NAME = "MANIFEST.sha256"


class Usage(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Usage(message)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk_files(folder):
    """Yield absolute file paths under folder (links to folders not followed)."""
    for root, _dirs, names in os.walk(folder, followlinks=False):
        for n in names:
            yield os.path.join(root, n)


def rel(base, path):
    return Path(os.path.relpath(path, base)).as_posix()


def excluded(manifest):
    m = os.path.realpath(manifest)
    return {m, os.path.realpath(os.path.join(os.path.dirname(m), SHA_NAME))}


def cmd_write(a):
    base = os.path.abspath(a.base)
    manifest = os.path.abspath(a.manifest)
    sha_file = os.path.join(os.path.dirname(manifest), SHA_NAME)
    if os.path.lexists(manifest) or os.path.lexists(sha_file):
        raise Usage("manifest already exists")
    paths = [posixpath.normpath(p) for p in a.paths]
    skip = excluded(manifest)
    found = {}
    for p in paths:
        full = os.path.join(base, p)
        if not os.path.lexists(full):
            raise Usage(f"path does not exist under base: {p}")
        files = walk_files(full) if os.path.isdir(full) else [full]
        for f in files:
            if os.path.realpath(f) in skip:
                continue
            found[rel(base, f)] = f
    entries = [{"path": r, "bytes": os.path.getsize(f), "sha256": sha256_of(f)} for r, f in sorted(found.items())]
    doc = {"schema": SCHEMA, "commit": a.commit, "paths": paths, "files": entries}
    data = (json.dumps(doc, indent=1) + "\n").encode()
    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    with open(manifest, "wb") as f:
        f.write(data)
    with open(sha_file, "w") as f:
        f.write(f"{hashlib.sha256(data).hexdigest()}  {os.path.basename(manifest)}\n")
    print(f"baseline: {len(entries)} files listed")
    return 0


def load_manifest(path):
    try:
        with open(path) as f:
            doc = json.load(f)
        if doc.get("schema") != SCHEMA:
            raise ValueError("wrong schema")
        return doc
    except (OSError, ValueError) as e:
        raise Usage(f"cannot read manifest {path}: {e}")


def cmd_verify(a):
    base = os.path.abspath(a.base)
    doc = load_manifest(a.manifest)
    files = doc["files"]
    if a.flip_bit:
        pick = next((e for e in files if e["bytes"] > 0 and e["path"].endswith(".pfm")), None)
        if pick is None:
            pick = next((e for e in files if e["bytes"] > 0), None)
        if pick is None:
            print("control not detected")
            return 0
        full = os.path.join(base, pick["path"])
        if not os.path.isfile(full):
            print(f"MISSING {pick['path']}")
            return 1
        with open(full, "rb") as f:
            data = bytearray(f.read())
        data[-1] ^= 1
        if len(data) != pick["bytes"] or hashlib.sha256(bytes(data)).hexdigest() != pick["sha256"]:
            print(f"MISMATCH {pick['path']}")
            return 1
        print("control not detected")
        return 0
    mismatched = missing = extra = 0
    listed = {e["path"] for e in files}
    for e in files:
        full = os.path.join(base, e["path"])
        if not os.path.isfile(full):
            print(f"MISSING {e['path']}")
            missing += 1
        elif os.path.getsize(full) != e["bytes"] or sha256_of(full) != e["sha256"]:
            print(f"MISMATCH {e['path']}")
            mismatched += 1
    skip = excluded(a.manifest)
    for p in doc["paths"]:
        full = os.path.join(base, p)
        if not os.path.isdir(full):
            continue
        for f in sorted(walk_files(full)):
            if os.path.realpath(f) in skip:
                continue
            r = rel(base, f)
            if r not in listed:
                print(f"EXTRA {r}")
                extra += 1
                listed.add(r)
    verified = len(files) - missing
    print(f"baseline: {verified} files verified, {mismatched} mismatched, {missing} missing, {extra} extra")
    return 0 if mismatched == missing == extra == 0 else 1


def collect(folder, suffix):
    return {rel(folder, f): f for f in walk_files(folder) if f.endswith(suffix)}


def cmd_diff(a):
    for d in (a.left, a.right):
        if not os.path.isdir(d):
            raise Usage(f"not a folder: {d}")
    left, right = collect(a.left, a.suffix), collect(a.right, a.suffix)
    compared = different = 0
    for r in sorted(left):
        if r not in right:
            print(f"ONLY-LEFT {r}")
            continue
        compared += 1
        if sha256_of(left[r]) != sha256_of(right[r]):
            print(f"DIFFERENT {r}")
            different += 1
    only_left = sum(1 for r in left if r not in right)
    only_right = [r for r in sorted(right) if r not in left]
    for r in only_right:
        print(f"ONLY-RIGHT {r}")
    print(f"diff: {compared} compared, {different} different, {only_left} only left, {len(only_right)} only right")
    return 0 if compared > 0 and different == only_left == len(only_right) == 0 else 1


def main(argv):
    parser = Parser(prog="f17_baseline.py")
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--base", required=True)
    w.add_argument("--manifest", required=True)
    w.add_argument("--commit", required=True)
    w.add_argument("paths", nargs="+")
    v = sub.add_parser("verify")
    v.add_argument("--base", required=True)
    v.add_argument("--manifest", required=True)
    v.add_argument("--flip-bit", action="store_true")
    d = sub.add_parser("diff")
    d.add_argument("left")
    d.add_argument("right")
    d.add_argument("--suffix", required=True)
    try:
        a = parser.parse_args(argv)
        return {"write": cmd_write, "verify": cmd_verify, "diff": cmd_diff}[a.command](a)
    except Usage as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
