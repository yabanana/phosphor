#!/usr/bin/env python3
"""Tests of tools/f17_baseline.py (F17 ticket 01). Plain script: prints FAIL lines, then OK or FAILED <n>."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TOOL = Path(__file__).resolve().parent / "f17_baseline.py"


def run(*args):
    p = subprocess.run([sys.executable, "-I", str(TOOL), *map(str, args)], capture_output=True, text=True)
    return p.returncode, p.stdout.splitlines(), p.stderr


def put(root, rel, data):
    f = Path(root) / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def load(path):
    return json.loads(Path(path).read_text())


def test_01_manifest_lists_every_file_sorted():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/b/x.pfm", b"xx")
        put(t, "r/a.png", b"a")
        rc, out, _ = run("write", "--base", t, "--manifest", Path(t) / "m" / "MANIFEST.json", "--commit", "abc", "r")
        check(rc == 0, f"write exit {rc}")
        m = load(Path(t) / "m" / "MANIFEST.json")
        check(m["schema"] == "phos.f17-baseline.v1" and m["commit"] == "abc" and m["paths"] == ["r"], f"header {m}")
        paths = [e["path"] for e in m["files"]]
        check(paths == ["r/a.png", "r/b/x.pfm"], f"paths {paths}")
        check("baseline: 2 files listed" in out, f"output {out}")
        sha = (Path(t) / "m" / "MANIFEST.sha256").read_text()
        want = hashlib.sha256((Path(t) / "m" / "MANIFEST.json").read_bytes()).hexdigest()
        check(sha == f"{want}  MANIFEST.json\n", f"sha file {sha!r}")


def test_01_empty_file_has_the_known_digest():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/e.bin", b"")
        run("write", "--base", t, "--manifest", Path(t) / "m" / "MANIFEST.json", "--commit", "abc", "r")
        e = load(Path(t) / "m" / "MANIFEST.json")["files"][0]
        check(e["sha256"] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", f"sha {e}")
        check(e["bytes"] == 0, f"bytes {e}")


def test_01_verify_detects_a_flipped_bit():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/a.png", b"abcd")
        man = Path(t) / "m" / "MANIFEST.json"
        run("write", "--base", t, "--manifest", man, "--commit", "abc", "r")
        rc, out, _ = run("verify", "--base", t, "--manifest", man)
        check(rc == 0, f"intact verify exit {rc}: {out}")
        put(t, "r/a.png", b"abce")
        rc, out, _ = run("verify", "--base", t, "--manifest", man)
        check(rc == 1, f"flipped verify exit {rc}")
        check("MISMATCH r/a.png" in out, f"output {out}")


def test_01_verify_detects_missing_and_extra():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/a.png", b"a")
        put(t, "r/b.png", b"b")
        man = Path(t) / "m" / "MANIFEST.json"
        run("write", "--base", t, "--manifest", man, "--commit", "abc", "r")
        (Path(t) / "r" / "b.png").unlink()
        put(t, "r/new.png", b"n")
        rc, out, _ = run("verify", "--base", t, "--manifest", man)
        check(rc == 1, f"exit {rc}")
        check("MISSING r/b.png" in out and "EXTRA r/new.png" in out, f"output {out}")
        check(out[-1].startswith("baseline: ") and out[-1].endswith(", 0 mismatched, 1 missing, 1 extra"), f"summary {out}")


def test_01_manifest_inside_a_listed_folder_is_not_extra():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/a.png", b"a")
        put(t, "r/b.png", b"b")
        man = Path(t) / "r" / "MANIFEST.json"
        rc, _, _ = run("write", "--base", t, "--manifest", man, "--commit", "abc", "r")
        check(rc == 0, f"write exit {rc}")
        check([e["path"] for e in load(man)["files"]] == ["r/a.png", "r/b.png"], "manifest listed itself")
        rc, out, _ = run("verify", "--base", t, "--manifest", man)
        check(rc == 0, f"exit {rc}: {out}")
        check(out[-1:] == ["baseline: 2 files verified, 0 mismatched, 0 missing, 0 extra"], f"output {out}")


def test_01_flip_bit_control_fails_on_an_intact_baseline():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/a.pfm", b"")
        put(t, "r/b.pfm", b"\x00\x01\x02")
        man = Path(t) / "m" / "MANIFEST.json"
        run("write", "--base", t, "--manifest", man, "--commit", "abc", "r")
        before = (Path(t) / "r" / "b.pfm").read_bytes()
        rc, out, _ = run("verify", "--base", t, "--manifest", man, "--flip-bit")
        check(rc == 1, f"exit {rc}: {out}")
        check(out == ["MISMATCH r/b.pfm"], f"output {out}")
        check((Path(t) / "r" / "b.pfm").read_bytes() == before, "control wrote to the baseline")


def test_01_manifest_is_deterministic_and_written_once():
    with tempfile.TemporaryDirectory() as t:
        put(t, "r/a.png", b"a")
        put(t, "r/s/b.pfm", b"bb")
        man1 = Path(t) / "m1" / "MANIFEST.json"
        run("write", "--base", t, "--manifest", man1, "--commit", "abc", "r")
        shutil.copytree(Path(t) / "r", Path(t) / "c" / "r")
        man2 = Path(t) / "m2" / "MANIFEST.json"
        run("write", "--base", Path(t) / "c", "--manifest", man2, "--commit", "abc", "r")
        check(man1.read_bytes() == man2.read_bytes(), "manifests of identical folders differ")
        rc, _, _ = run("write", "--base", t, "--manifest", man1, "--commit", "abc", "r")
        check(rc == 2, f"second write exit {rc}")
        rc, _, _ = run("write", "--base", t, "--manifest", Path(t) / "m3" / "MANIFEST.json", "--commit", "abc", "nope")
        check(rc == 2 and not (Path(t) / "m3").exists(), f"missing path exit {rc}")


def test_01_diff_reports_bit_different_captures():
    with tempfile.TemporaryDirectory() as t:
        put(t, "L/a.pfm", b"\x00\x00")
        put(t, "R/a.pfm", b"\x00\x01")
        put(t, "L/same.pfm", b"s")
        put(t, "R/same.pfm", b"s")
        put(t, "L/l.pfm", b"l")
        put(t, "R/r.pfm", b"r")
        put(t, "L/ignored.png", b"1")
        rc, out, _ = run("diff", Path(t) / "L", Path(t) / "R", "--suffix", ".pfm")
        check(rc == 1, f"exit {rc}")
        check("DIFFERENT a.pfm" in out and "ONLY-LEFT l.pfm" in out and "ONLY-RIGHT r.pfm" in out, f"output {out}")
        check("diff: 2 compared, 1 different, 1 only left, 1 only right" in out, f"summary {out}")
        put(t, "R/a.pfm", b"\x00\x00")
        (Path(t) / "L" / "l.pfm").unlink()
        (Path(t) / "R" / "r.pfm").unlink()
        rc, out, _ = run("diff", Path(t) / "L", Path(t) / "R", "--suffix", ".pfm")
        check(rc == 0 and "diff: 2 compared, 0 different, 0 only left, 0 only right" in out, f"equal {rc} {out}")
        rc, _, _ = run("diff", Path(t) / "nope", Path(t) / "R", "--suffix", ".pfm")
        check(rc == 2, f"usage exit {rc}")


def main():
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_01_") and callable(fn):
            try:
                fn()
            except Exception as e:
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("OK" if failed == 0 else f"FAILED {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
