#!/usr/bin/env python3
"""R7 rev. 6: per command (key) archive misses of two run_cmds.py log folders, base vs new, with the descriptors that missed only in new
(or only in base).  The key is the command's --material-scenario (or the --scene file stem / --bench) plus the options that differ inside
the list.  Usage: miss_keys.py NAME BASE_LOGS NEW_LOGS [KEYS_TSV]  (KEYS_TSV: index<TAB>tool<TAB>key ... as rtset-keys.txt)"""
import collections
import pathlib
import re
import sys

PIPE = re.compile(r"^PIPELINES requests (\d+) \| archive hits (\d+), misses (\d+)")
MISS = re.compile(r"Pipeline archive miss: ([^(]+?) \(")
name, base, new = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
labels = {}
if len(sys.argv) > 4:
    for line in pathlib.Path(sys.argv[4]).read_text().splitlines():
        parts = line.split("\t")
        labels[f"{parts[0]}.log"] = parts[2]


def facts(path):
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    argv = lines[0].split() if lines else []
    pipes = [m for m in (PIPE.match(l) for l in lines if l.startswith("PIPELINES ")) if m]
    misses = int(pipes[-1].group(3)) if pipes else None
    return argv, misses, collections.Counter(m.group(1).strip() for m in (MISS.search(l) for l in lines) if m)


def label(fname, argv):
    if fname in labels:
        return labels[fname]
    def opt(o):
        return argv[argv.index(o) + 1] if o in argv else None
    key = opt("--material-scenario") or (pathlib.Path(opt("--scene")).stem if opt("--scene") else f"bench{opt('--bench')}")
    rig = opt("--corpus-rig")
    return key + (f" rig {rig}" if rig else "") + f" rt={opt('--rt')} tr={opt('--transparency')} tm={opt('--transmission')}"


rows, more, fewer, tb, tn = [], 0, 0, 0, 0
for b in sorted(base.glob("*.log")):
    n = new / b.name
    if not n.exists():
        rows.append(f"  {b.name} missing in new")
        continue
    ab, mb, db = facts(b)
    an, mn, dn = facts(n)
    tb += mb or 0
    tn += mn or 0
    tag = "" if mb == mn else (" MORE" if (mn or 0) > (mb or 0) else " FEWER")
    more += tag == " MORE"
    fewer += tag == " FEWER"
    only_new = sorted((dn - db).elements())
    only_base = sorted((db - dn).elements())
    extra = (f" | only new: {', '.join(only_new)}" if only_new else "") + (f" | only base: {', '.join(only_base)}" if only_base else "")
    rows.append(f"  {b.name} {label(b.name, an)}: misses base {mb} new {mn}{tag}{extra}")
print(f"MISSKEYS {name}: logs {len(rows)} | total misses base {tb} new {tn} | keys with more {more}, fewer {fewer}")
for r in rows:
    print(r)
