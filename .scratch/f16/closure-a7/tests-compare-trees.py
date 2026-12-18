"""Bitwise comparison of two capture trees: every image-like file (pfm, png, bin, raw) present in A must exist in B with identical bytes.

  python3 -I compare_trees.py A B
"""
import hashlib
import pathlib
import sys

EXT = {".pfm", ".png", ".bin", ".raw", ".exr", ".tif"}
a, b = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


files = sorted(p for p in a.rglob("*") if p.is_file() and p.suffix in EXT)
same = differ = missing = 0
by_dir = {}
for p in files:
    rel = p.relative_to(a)
    q = b / rel
    top = rel.parts[0]
    stats = by_dir.setdefault(top, [0, 0, 0])
    if not q.exists():
        missing += 1
        stats[2] += 1
        print("MISSING", rel)
    elif digest(p) == digest(q):
        same += 1
        stats[0] += 1
    else:
        differ += 1
        stats[1] += 1
        print("DIFFERS", rel)
print(f"files compared: {len(files)} identical {same} differing {differ} missing {missing}")
for top, (s, d, m) in sorted(by_dir.items()):
    print(f"  {top}: identical {s} differing {d} missing {m}")
