#!/usr/bin/env python3
"""Compare every image/data file of two capture trees (same relative paths): byte identity, and for PFM files the number of differing
pixels and the largest difference in ULP (float32 bit distance).  Usage: cmp_trees.py A B [--ext .pfm,.png,...]"""
import array
import pathlib
import struct
import sys

EXTS = (".pfm", ".png", ".npy", ".bin", ".exr")


def read_pfm(p):
    data = p.read_bytes()
    parts = []
    pos = 0
    for _ in range(3):
        end = data.index(b"\n", pos)
        parts.append(data[pos:end].strip())
        pos = end + 1
    kind = parts[0]
    w, h = map(int, parts[1].split())
    scale = float(parts[2])
    ch = 3 if kind == b"PF" else 1
    a = array.array("f")
    a.frombytes(data[pos:pos + 4 * w * h * ch])
    if scale > 0:
        a.byteswap()
    return w, h, ch, a


def ulp_key(f):
    i = struct.unpack("<i", struct.pack("<f", f))[0]
    return i if i >= 0 else -(i & 0x7FFFFFFF)


def main():
    a, b = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file() and p.suffix in EXTS)
    same = differ = missing = 0
    for rel in files:
        pa, pb = a / rel, b / rel
        if not pb.exists():
            print(f"MISSING {rel}")
            missing += 1
            continue
        if pa.read_bytes() == pb.read_bytes():
            same += 1
            continue
        differ += 1
        if rel.suffix == ".pfm":
            wa, ha, ca, da = read_pfm(pa)
            wb, hb, cb, db = read_pfm(pb)
            if (wa, ha, ca) != (wb, hb, cb):
                print(f"DIFF {rel}: size {wa}x{ha}x{ca} vs {wb}x{hb}x{cb}")
                continue
            px = set()
            maxulp = 0
            maxabs = 0.0
            for i in range(len(da)):
                if da[i] != db[i] or (da[i] != da[i]) != (db[i] != db[i]):
                    px.add(i // ca)
                    u = abs(ulp_key(da[i]) - ulp_key(db[i]))
                    maxulp = max(maxulp, u)
                    maxabs = max(maxabs, abs(da[i] - db[i]))
            print(f"DIFF {rel}: {len(px)} px of {wa * ha}, max {maxulp} ULP, max abs {maxabs:.6g}")
        else:
            print(f"DIFF {rel}: bytes differ")
    extra = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file() and p.suffix in EXTS and not (a / p.relative_to(b)).exists())
    for rel in extra:
        print(f"EXTRA-IN-B {rel}")
    print(f"SUMMARY files={len(files)} identical={same} differ={differ} missing={missing} extra={len(extra)}")
    return 0 if differ == 0 and missing == 0 and not extra else 1


if __name__ == "__main__":
    sys.exit(main())
