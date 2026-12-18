#!/usr/bin/env python3
"""Dry run of a closure step fragment through the real battery executor (tools/f16_battery.py), on the device.

  python3 -I tools/heavy_lock.py run --weight 2 --holder gpu:steps -- \
      python3 -I .scratch/f16/closure-a7/steps-notes/dry_run.py FRAGMENT.json FRAGMENT.md --out DIR [--only ID ...] [--skip ID ...] [--plan]

The fragment's steps (ids `STEPS.<label>`) are loaded exactly as check-manifest loads them, turned into the driver's Steps (entry_step) and run in the
fragment's order through Battery.run_step: placeholder expansion, lock-class validation, the log, the verdict (judge) and the builtins
(compare-files / log-check / report-check) are the driver's own.  The battery root `DIR/root` is a symlink to this worktree (whose `build/` holds
the links of the phase inputs and `build/release` = the phase binary).  Differences from the battery proper (the dry run is already inside one
weight-2 session): `{HEAVY:x}` wrappers are stripped when the command runs, and raw-flock tools (f15_check, f15_corpus, f13_f14_check, f15_chess_check) get a private `--gpu-lock`
file.  Writes only under DIR.  Exit 0 = every step met its expectation; the table is printed and written to DIR/dry-run-table.md.
"""
import argparse
import dataclasses
import json
import os
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO / "tools"))
import f16_battery as fb  # noqa: E402

RAW_FLOCK = ("f15_check.py", "f15_corpus.py", "f13_f14_check.py", "f15_chess_check.py")


def convert_patch_run(entry, binaries):
    """Dry run only: this worktree's driver has no `patch-run` (WP BAT's closure branch adds it).  The patch tree of a patch-run is replaced by a binary
    built beforehand with the same patch (--variant-bin BASE=PATH, BASE = root or a marker name): the embedded `run` becomes an ordinary step of the
    same id whose `{BIN}` is that binary.  The patch application and the slot build themselves are exercised by WP BAT's tests and its prebuild."""
    if entry.get("type") != "patch-run":
        return entry
    path = binaries.get(entry["base"])
    if path is None:
        raise SystemExit(f"no --variant-bin for the base {entry['base']!r} of {entry['id']}")
    plain = {key: entry[key] for key in ("id", "anchor", "class", "row", "why") if key in entry}
    plain.update(entry["run"])
    return json.loads(json.dumps(plain).replace("{BIN}", path).replace("{BASE_BIN}", path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant-bin", action="append", default=[], metavar="BASE=PATH",
                    help="dry run only: the binary built with a patch-run's patch for the base `root` or a marker name; patch-run steps then run as plain steps")
    ap.add_argument("json_file")
    ap.add_argument("md_file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--plan", action="store_true", help="print the expanded commands only")
    ap.add_argument("--stem", default="STEPS")
    ap.add_argument("--seed", action="append", default=[], metavar="ID=PATH",
                    help="a finished step of an earlier battery: PATH is its run folder; recorded as a PASS run r1 of ID (ID is the executor id, e.g. 24.12.d)")
    ap.add_argument("--seed-check", metavar="PATH", help="a row-18 attempt folder (f16-check/aN) recorded with a PASS completeness line as a1")
    ap.add_argument("--seed-costs", metavar="PATH", help="a costs folder linked as DIR/costs")
    ap.add_argument("--extra-marker", action="append", default=[], metavar="NAME=SHA", help="dry run only: a marker entry added to the temporary markers.json (a marker the closure asks MARK to create)")
    ap.add_argument("--build-marker", action="append", default=[], metavar="NAME", help="build this marker through the driver's own 1.8 steps before the fragment's steps (needs the heavy lock: run inside the weight-2 session)")
    ap.add_argument("--band-extra", default="", help="dry run only: words appended to every `f16_band.py run` (e.g. '--rest 1 --settle 1 --max-load 1000': the timing steps are timed by the orchestrator, here they only have to execute and judge)")
    ap.add_argument("--table", default="dry-run-table.md")
    ap.add_argument("--marker", action="append", default=[], metavar="NAME=PATH", help="a marker folder of an earlier battery (markers/NAME), linked")
    args = ap.parse_args()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root_link = out / "root"
    if not root_link.exists():
        root_link.symlink_to(REPO)
    sha_src = pathlib.Path("/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/f16-final-a6/binary.sha256")
    if not (out / "binary.sha256").exists():
        shutil.copy(sha_src, out / "binary.sha256")
    (out / "head.txt").write_text(fb.subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout)

    def record(row, sid, name):
        with open(out / "steps.txt", "a") as handle:
            handle.write(f"00:00:00 row {row} step {sid} r1 exit 0 PASS {name}\n")

    for item in args.seed:
        sid, _, path = item.partition("=")
        row = int(sid.split(".", 1)[0])
        target = out / "rows" / f"{row:02d}" / sid / "r1"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)
            record(row, sid, "seeded")
    if args.seed_check:
        target = out / "f16-check" / "a1"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(args.seed_check)
            record(18, "18.C", "completeness a1")
    if args.seed_costs and not (out / "costs").exists():
        (out / "costs").symlink_to(args.seed_costs)
    for item in args.marker:
        name, _, path = item.partition("=")
        target = out / "markers" / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)

    steps = json.loads(pathlib.Path(args.json_file).read_text())
    if args.variant_bin:
        steps = [convert_patch_run(entry, dict(item.partition("=")[::2] for item in args.variant_bin)) for entry in steps]
    md = pathlib.Path(args.md_file).read_text()
    stem = args.stem
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "manifest").mkdir()
        doc = {"schema": "phos.f16-battery-brief.v1", "brief": stem, "procedure_sha256": "0" * 64, "gates": {}, "steps": steps}
        (tmp / "manifest" / f"{stem}.json").write_text(json.dumps(doc))
        markers_doc = json.loads((REPO / "tools" / "f16_battery" / "markers.json").read_text())
        for item in args.extra_marker:
            name, _, sha = item.partition("=")
            markers_doc["markers"][name] = {"commit": sha, "source": f"commit {sha}", "why": "closure a7 dry run: a marker requested from MARK"}
        (tmp / "manifest" / "markers.json").write_text(json.dumps(markers_doc))
        manifest = fb.load_manifest(tmp / "manifest")
    by_id = {}
    for items in manifest.steps.values():
        for step in items:
            by_id[step.id.split(".", 1)[1]] = step      # executor id = <row>.<file id>
    ctx = fb.Context(out, REPO, tmp / "manifest")

    real_runner = fb.default_runner

    def runner(argv, env, cwd, log_path, timeout):
        argv = list(argv)
        base = os.path.basename
        # `{HEAVY:x}` expands to a heavy_lock.py wrapper (kept, so the driver's own lock-class validation sees it); the dry run already holds the
        # weight-2 lock and the lock is not re-entrant: run the wrapped command directly.
        for index, word in enumerate(argv):
            if base(word) == "heavy_lock.py" and "--" in argv[index:]:
                argv = argv[argv.index("--", index) + 1:]
                break
        if args.band_extra and any(base(word) == "f16_band.py" for word in argv) and "run" in argv:
            argv += args.band_extra.split()
        for index, word in enumerate(argv):
            if base(word) in RAW_FLOCK and "--gpu-lock" not in argv:
                argv += ["--gpu-lock", str(out / "private-gpu.lock")]
                break
        # the same tools inside a `zsh -c` script string: the option goes right after the tool's name (argparse takes options anywhere)
        if len(argv) >= 3 and base(argv[0]) == "zsh" and argv[1] == "-c":
            script = argv[2]
            for tool in RAW_FLOCK:
                if f"tools/{tool} " in script and "--gpu-lock" not in script:
                    script = script.replace(f"tools/{tool} ", f"tools/{tool} --gpu-lock {out / 'private-gpu.lock'} ")
            argv[2] = script
        return real_runner(argv, env, cwd, log_path, timeout)

    battery = fb.Battery(ctx, runner=runner, manifest=manifest, options=fb.Options())
    table = []
    for name in args.build_marker:
        battery.building.append(name)
        for item in battery.marker_steps(name):
            if isinstance(item, str):
                print(item)
                continue
            battery.finalize(item)
            print(f"== {item.id} [{item.lock}] {item.name[:100]}", flush=True)
            verdict = battery.run_step(item)
            print(f"   -> {verdict}", flush=True)
            if verdict != "PASS":
                print(f"marker {name} did not build")
                return 1
    ordered = [e["id"] for e in steps]
    wanted = [i for i in ordered if (not args.only or i in args.only or i.split(".", 1)[1] in args.only) and i not in args.skip]
    ok_all = True
    for sid in wanted:
        step = by_id[sid]
        for item in battery.manifest_items(step):
            if isinstance(item, str):
                print(item)
                continue
            battery.finalize(item)
            if args.plan:
                print(battery.plan_line(item))
                continue
            print(f"== {item.id} [{item.lock}] {item.name[:120]}", flush=True)
            verdict = battery.run_step(item)
            log = fb.step_log(out, item.id, fb.next_run(out, item.id) - 1)
            text = log.read_text(errors="replace") if log.exists() else ""
            tail = "\n".join(text.rstrip().splitlines()[-6:])
            record = fb.read_steps(out)[-1]
            print(f"   -> {verdict} (exit {record.exit}) {record.name[-100:]}\n{tail}\n", flush=True)
            table.append((item.id, verdict, record.exit, tail.splitlines()[-1] if tail else ""))
            if verdict not in ("PASS", "OPEN-OWNER", "MANUAL"):
                ok_all = False
    if not args.plan:
        lines = ["| step | verdict | exit | last log line |", "|---|---|---|---|"]
        lines += [f"| {a} | {b} | {c} | {d[:110].replace('|', '/')} |" for a, b, c, d in table]
        (out / args.table).write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
