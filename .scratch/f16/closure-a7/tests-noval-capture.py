#!/usr/bin/env python3
"""F16 closure round (attempt 7), writer TESTS, review round 3 (item 3c): key captures WITHOUT shader validation and WITH the pipeline archive.

  python3 -I tests-noval-capture.py --run BINARY OUTDIR KEY [KEY ...]     one renderer process per key (the caller holds the GPU lock)
  python3 -I tests-noval-capture.py --compare BASE_OUTDIR NEW_OUTDIR       image bytes per key, archive-miss pipelines per binary

The captures are tools/f16_check.py's own commands (capture_command: the same options, `--pipeline-sync`, no `--no-pipeline-archive`, no MTL_* validation
variables), so the metal-tt baked pipelines are the ones that run.  f16_check refuses such a capture ("error/validation failure in log") whenever the
archive misses a pipeline, because the miss is logged as an INFO line that quotes Metal's "Failed with error:".  Here the log is not judged: the
images are (engine.pfm bytes, sha256), and every missed pipeline is listed per binary, so a baseline-only or new-only miss shows.  The exit status of
the renderer and its EXIT marker are still required to be 0.  summary.json in OUTDIR; exit 0 when every capture ran, 1 when --compare finds a
differing image or a different set of missed pipelines, 2 usage.
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402

MISS = re.compile(r"Pipeline archive miss: (.+?) \(Failed with error")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(binary, outdir, keys):
    registry = f16_check.load_registry()
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"binary": str(binary), "keys": {}}
    failed = False
    for key in keys:
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        command = f16_check.capture_command(binary, registry.keys[key], folder)
        assert "--no-pipeline-archive" not in command, command
        with open(folder / "engine.log", "wb") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode
        text = (folder / "engine.log").read_text(errors="replace")
        marker = re.findall(r"^EXIT (\d+)$", text, re.M)
        pfm = folder / "engine.pfm"
        entry = {"exit": code, "exit_marker": int(marker[-1]) if marker else None, "misses": sorted(set(MISS.findall(text))),
                 "miss_lines": len(MISS.findall(text)), "pfm_sha256": sha256(pfm) if pfm.is_file() else None}
        entry["ok"] = code == 0 and entry["exit_marker"] == 0 and entry["pfm_sha256"] is not None
        failed |= not entry["ok"]
        summary["keys"][key] = entry
        print(f"{key}: exit {code} marker {entry['exit_marker']} archive-miss lines {entry['miss_lines']} ({len(entry['misses'])} pipelines) "
              f"pfm {str(entry['pfm_sha256'])[:16]}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 1 if failed else 0


def compare(base_dir, new_dir):
    base = json.loads((pathlib.Path(base_dir) / "summary.json").read_text())["keys"]
    new = json.loads((pathlib.Path(new_dir) / "summary.json").read_text())["keys"]
    problems = 0
    for key in sorted(set(base) | set(new)):
        b, n = base.get(key), new.get(key)
        if not b or not n or not (b["ok"] and n["ok"]):
            print(f"{key}: a capture is missing or failed (base {b and b['ok']}, new {n and n['ok']})")
            problems += 1
            continue
        same = b["pfm_sha256"] == n["pfm_sha256"]
        miss_same = b["misses"] == n["misses"]
        print(f"{key}: image {'IDENTICAL' if same else 'DIFFERS'} (sha256 {b['pfm_sha256'][:16]}); archive-miss pipelines base {len(b['misses'])} new "
              f"{len(n['misses'])} ({'same set' if miss_same else 'DIFFERENT SET'})")
        for name in sorted(set(b["misses"]) | set(n["misses"])):
            where = ("base+new" if name in b["misses"] and name in n["misses"] else "base only" if name in b["misses"] else "new only")
            print(f"    miss [{where}] {name}")
        problems += (not same) + (not miss_same)
    print(f"compared {len(set(base) | set(new))} captures, {problems} problem(s)")
    return 1 if problems else 0


def main(argv):
    if len(argv) >= 4 and argv[0] == "--run":
        return run(argv[1], argv[2], argv[3:])
    if len(argv) == 3 and argv[0] == "--compare":
        return compare(argv[1], argv[2])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
