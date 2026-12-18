#!/usr/bin/env python3
"""F16 closure (rule O7): GPU allocations of the decal capture rigs and the temporal decal clips, per frame, before and after the engine fix.

Every run of a rig of tools/f16_decal_check.py, f16_decal_texture.py, f16_decal_shade.py, f16_decal_attach.py and f16_decal_overflow.py (by default
the first run of each rig: one run per runner key; --all-runs for every distinct one) and every case of the decal clip group of
tools/f16_clip_check.py (plus its unlit-temporal and attached cases) goes through the renderer once, on the binary under test, with
PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 (src/platform/metal/gpu_memory.cpp: every counted allocation, with the frame it happens in).  The report's
`gpu_allocations` and the trace give, per run: the total, the allocations of the first frame (the lazily created per-resolution resources of
the lighting stack: engine-wide, not decal or capture specific), and the allocations after it.  Modes:
  frozen   the rig's own command (`--warmup 0`): every allocation of frame 0 counts (rule O7 counts measured frames, and the first frame of a
           `--warmup 0` run is also its load frame);
  warmed   the same command with `--warmup W --frames N-W` (W = 8, the total of frames and the capture frame unchanged): measured frames
           after the warm-up; gpu_allocations must be 0.  A capture of a guide signal adds passes to its capture frame's graph and the
           transient heap grows there (one allocation, frame 127 of a rig): that is the capture's own variant, see `twin`.
  twin     warmed without the capture's one-shot outputs (--capture-linear*, --export-reference, ...: row 23.2 of tools/f16_battery.py, the
           way every other capture key's rule O7 is evidenced); gpu_allocations must be 0.
`--window N` (frozen only) judges a `--warmup 0` run the way rule O7 reads it for the engine's first-use window: frames 0..N-1 (N = 2: the first
`prepareFrame` of every subsystem and the BLAS compaction of frame 1, whose size needs a GPU read-back) are listed with their labels and allowed,
and the run FAILS when any allocation lands at a later frame, when the binary prints no frame index (it cannot show the window), or when the
trace names fewer allocations than the report counts.  Exit 1, with the late labels printed (`LATE:` lines).
`--validate` runs each command under MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 with --no-pipeline-archive --pipeline-sync (archive lookups are
rejected under shader validation) through tools/run_checked.py --record, then tools/f16_collect.py --only metal, and records the message counts.
The sha256 of every capture file is recorded, so two sweeps (the phase binary and the closure binary) are compared with --compare.

  f16_o7_sweep.sh BINARY OUTDIR [--mode frozen|warmed|twin] [--window N] [--validate] [--ticket T ...] [--only SUBSTRING|@NAME ...] [--exclude SUBSTRING ...] [--all-runs] [--warmup W] [--list]
  f16_o7_sweep.sh --compare A/results.json B/results.json

Tickets: 38b1 and 38b2 (tools/f16_decal_check.py rigs), 38c (overflow), 39 (texture), 40 (shade), 41 (attach), 42 (the clips).
Exit 0 when every run exited 0 and the checks of the mode hold (warmed and twin: gpu_allocations == 0; validate: 0 unmatched messages), 1 when one fails.
Run through tools/f16_o7_sweep.sh (numpy comes from the offline uv cache: f16_decal_check imports it).  One renderer process at a time, inside
the caller's GPU lock.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_clip_check  # noqa: E402
import f16_decal_check  # noqa: E402

WARMUP = 8
TRACE = re.compile(r"GPU allocation (\d+)(?: \(frame (\d+)\))?: (.*)$")  # binaries before the frame index print no frame: -1
VALIDATION_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog", "MTL_SHADER_VALIDATION": "1",
                  "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}


def slug(text):
    return re.sub(r"[^A-Za-z0-9._@-]+", "_", text)


def _rig_runs(spec):
    """(Run, mode) of every run of a rig spec: a run is a Run (the rig's `mode`) or a (Run, mode) pair (the texture, shade and attach modules)."""
    for entry in spec["runs"]:
        if isinstance(entry, f16_decal_check.Run):
            yield entry, spec.get("modes", {}).get(entry.name, spec["mode"])
        else:
            yield entry


def _overflow_rigs():
    """tools/f16_decal_overflow.py: every valid scene x form plan as {name: {"runs": [(Run, mode)]}}."""
    import f16_decal_overflow

    rigs = {}
    for scene in f16_decal_overflow.SCENES:
        for form in (None, *f16_decal_overflow.FORMS):
            name = scene if form is None else f"{scene}+{form}"
            try:
                plan = f16_decal_overflow.plan(name)
            except ValueError:
                continue
            rigs[name] = {"runs": [(run, plan["mode"]) for run in plan["runs"]]}
    return rigs


def rig_configs(binary, folder):
    """One entry per distinct run (scene, mode, signal, frame, extras, env) of every rig of tools/f16_decal_check.py, f16_decal_texture.py,
    f16_decal_shade.py, f16_decal_attach.py and f16_decal_overflow.py: {name, command, env, folder, family, rig, first}; `first` marks the
    first run of its rig (the default selection: one run per runner key)."""
    import f16_decal_attach
    import f16_decal_shade
    import f16_decal_texture

    families = (("dc", f16_decal_check.RIGS), ("tex", f16_decal_texture.RIGS), ("shade", f16_decal_shade.RIGS),
                ("attach", f16_decal_attach.RIGS), ("ovf", _overflow_rigs()))
    out = []
    for family, rigs in families:
        for rig, spec in rigs.items():
            seen = set()
            for run, mode in _rig_runs(spec):
                key = (run.scene, mode, run.signal, run.frame, run.extras, run.env)
                if key in seen:
                    continue
                seen.add(key)
                name = slug(f"rig.{family}.{rig}.{run.name}")
                run_folder = pathlib.Path(folder) / name
                command = f16_decal_check.build_command(binary, run_folder, run, mode, False)
                out.append({"name": name, "command": command, "env": dict(run.env), "folder": run_folder, "family": family, "rig": rig,
                            "first": len(seen) == 1})
    return out


def replay_configs(binary, folder, records):
    """A sample of NON-decal capture runs: the first run per material scenario of the attempt-6 O7 records (JSON lines: argv without the
    binary, exit, alloc) that exited 0 with gpu_allocations > 0, its output paths (anything under the recorded `f16-o7-a6` tree) redirected
    into `folder`."""
    out, seen = [], set()
    for line in pathlib.Path(records).read_text().splitlines():
        record = json.loads(line)
        if not isinstance(record, dict) or record.get("exit") != 0 or not record.get("alloc"):
            continue
        argv = record["argv"]
        scenario = argv[argv.index("--material-scenario") + 1] if "--material-scenario" in argv else "none"
        if scenario.startswith("decal") or scenario in seen:
            continue
        seen.add(scenario)
        name = slug(f"replay.{scenario}")
        run_folder = pathlib.Path(folder) / name
        command = [str(binary)] + [str(run_folder / pathlib.Path(t).name) if t.startswith("/") and "/f16-o7-a6/" in t else t for t in argv]
        out.append({"name": name, "command": command, "env": {}, "folder": run_folder, "family": "replay", "rig": scenario, "first": True})
    return out


def clip_configs(binary, folder):
    """The decal clip group's cases (one control seed), without the 240-file sequence (the identity run keeps it)."""
    out = []
    for case, denoise, seed, extras, env in f16_clip_check.DECAL_CASES:
        run_folder = pathlib.Path(folder) / slug(f"clip.{case}")
        command = f16_clip_check.decal_clip_command(binary, run_folder, denoise, seed, extras)
        out.append({"name": f"clip.{case}", "command": command, "env": dict(env), "folder": run_folder, "family": "clip", "rig": case, "first": True})
    for case, make in (("decal-clip-unlit-temporal", f16_clip_check.decal_unlit_temporal_command),
                       ("decal-attached", f16_clip_check.decal_attached_clip_command)):
        run_folder = pathlib.Path(folder) / slug(f"clip.{case}")
        out.append({"name": f"clip.{case}", "command": make(binary, run_folder), "env": {}, "folder": run_folder, "family": "clip", "rig": case,
                    "first": True})
    return out


# ticket -> family of the rig tables its runner keys use (the rigs are the `"rig": "..."` values of tools/f16_keys/<ticket>.py)
TICKETS = {"38b1": "dc", "38b2": "dc", "38c": "ovf", "39": "tex", "40": "shade", "41": "attach", "42": "clip"}


def ticket_rigs(ticket):
    """The rig names of `ticket`'s keys; None for ticket 42 (every clip case)."""
    if ticket == "42":
        return None
    text = (HERE / "f16_keys" / f"{ticket}.py").read_text()
    return set(re.findall(r'"rig": "([^"]+)"', text))


def strip_option(command, option):
    out, skipping = [], False
    for token in command:
        if token.startswith("--"):
            skipping = token == option
        if not skipping:
            out.append(token)
    return out


def adapt(config, mode, warmup, strip_sequence, validate):
    """The command of `config` for the mode: frozen as built, warmed with the warm-up moved out of the frame count; validated adds
    --no-pipeline-archive (the clip commands carry --pipeline-sync already, the rig ones too)."""
    command = list(config["command"])
    if "--capture-linear-sequence" in command and strip_sequence:
        command = strip_option(strip_option(command, "--capture-linear-sequence"), "--capture-linear-signal")
    if mode in ("warmed", "twin") and "--frames" in command:
        current = int(command[command.index("--warmup") + 1]) if "--warmup" in command else 0
        if current < warmup:  # a command that already warms up longer is left as it is
            total = int(command[command.index("--frames") + 1]) + current  # frames rendered in all: unchanged
            warm = min(warmup, total // 2)  # `--frames 0` would run forever: a short command keeps at least half of its frames measured
            command = f16_check.replace_options(command, ["--warmup", str(warm), "--frames", str(total - warm)])
    if mode == "twin":  # row 23.2's warmed twin: the capture's one-shot outputs go (tools/f16_battery.py O7_OUTPUT_OPTIONS)
        import f16_battery

        drop = tuple(o for o in (*f16_battery.O7_OUTPUT_OPTIONS, "--capture-linear-sequence") if f16_battery.O7_REQUIRED_BY.get(o) not in command)
        command = f16_battery.without_options(command, drop)
    if validate:
        at = command.index("--report") if "--report" in command else len(command)
        command[at:at] = ["--no-pipeline-archive"]
        if "--pipeline-sync" not in command:
            command[at:at] = ["--pipeline-sync"]
    return command


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def capture_hashes(folder, keep):
    """{relative path: sha256} of the PFM captures under `folder`; a sequence is also folded into one digest; files go unless `keep`."""
    out, sequence = {}, []
    for path in sorted(pathlib.Path(folder).rglob("*.pfm")):
        digest = sha(path)
        out[str(path.relative_to(folder))] = digest
        if path.parent.name == "linear":
            sequence.append(digest)
    if sequence:
        out["linear/*"] = hashlib.sha256("".join(sequence).encode()).hexdigest() + f" ({len(sequence)} frames)"
        out = {k: v for k, v in out.items() if not (k.startswith("linear/") and k != "linear/*")}
    if not keep:
        for path in pathlib.Path(folder).rglob("*.pfm"):
            path.unlink()
        shutil.rmtree(pathlib.Path(folder) / "linear", ignore_errors=True)
        for snap in pathlib.Path(folder).glob("*-snap"):
            shutil.rmtree(snap, ignore_errors=True)
    return out


def parse_trace(log_text):
    """(total after 'Entering main loop', {frame: count}, {label: count in frames >= 1}) from the allocation trace."""
    lines = log_text.splitlines()
    start = next((i for i, line in enumerate(lines) if "Entering main loop" in line), None)
    frames, later = {}, {}
    if start is None:
        return 0, frames, later
    for line in lines[start:]:
        m = TRACE.search(line)
        if not m:
            continue
        frame = int(m.group(2)) if m.group(2) is not None else -1
        frames[frame] = frames.get(frame, 0) + 1
        if frame != 0:
            label = re.sub(r" \d+ bytes$", "", m.group(3))
            later[label] = later.get(label, 0) + 1
    return sum(frames.values()), frames, later


def first_frame_labels(log_text):
    """{label: count} of the allocations traced in frame 0 after 'Entering main loop' (what a `--warmup 0` run counts besides the later ones)."""
    lines = log_text.splitlines()
    start = next((i for i, line in enumerate(lines) if "Entering main loop" in line), len(lines))
    labels = {}
    for line in lines[start:]:
        m = TRACE.search(line)
        if m and m.group(2) == "0":
            label = re.sub(r" \d+ bytes$", "", m.group(3))
            labels[label] = labels.get(label, 0) + 1
    return labels


def window_report(log_text, window):
    """The first-use window of a frozen run: {labels_window: {label: count} of the frames < window, late: {frame: {label: count}} of the
    frames >= window, unknown_frame: allocations of a binary that prints no frame index}, from the allocation trace after 'Entering main loop'."""
    lines = log_text.splitlines()
    start = next((i for i, line in enumerate(lines) if "Entering main loop" in line), len(lines))
    labels, late, unknown = {}, {}, 0
    for line in lines[start:]:
        m = TRACE.search(line)
        if not m:
            continue
        label = re.sub(r" \d+ bytes$", "", m.group(3))
        if m.group(2) is None:
            unknown += 1
        elif int(m.group(2)) < window:
            labels[label] = labels.get(label, 0) + 1
        else:
            per_frame = late.setdefault(m.group(2), {})
            per_frame[label] = per_frame.get(label, 0) + 1
    return {"labels_window": labels, "late": late, "unknown_frame": unknown}


def window_failures(result, window):
    """Reasons why a frozen run breaks the first-use window rule (O7 for a `--warmup 0` run: frames 0 .. window-1 are the engine's first-use
    window, the first `prepareFrame` and the BLAS compaction; every later frame allocates nothing).  Empty when the rule holds."""
    reasons = []
    for frame, labels in sorted(result["late"].items(), key=lambda kv: int(kv[0])):
        reasons.append(f"{sum(labels.values())} allocation(s) in frame {frame}: " + ", ".join(f"{label} x{n}" for label, n in sorted(labels.items())))
    if result["unknown_frame"]:
        reasons.append(f"{result['unknown_frame']} allocation(s) without a frame index (a binary before the frame trace cannot evidence the window)")
    if result["gpu_allocations"] is None:
        reasons.append("the report has no gpu_allocations")
    elif result["traced_after_main_loop"] < result["gpu_allocations"]:
        reasons.append(f"the trace names {result['traced_after_main_loop']} allocations, the report counts {result['gpu_allocations']}")
    return reasons


def run_one(config, args, out_dir):
    folder = config["folder"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    command = adapt(config, args.mode, args.warmup, args.strip_sequence, args.validate)
    env = dict(os.environ, PHOSPHOR_TRACE_GPU_ALLOCATIONS="1", **config["env"])
    if args.validate:
        env.update(VALIDATION_ENV)
    started = time.time()
    log = folder / "log.txt"
    metal = None
    if args.validate:
        status = subprocess.run([sys.executable, "-I", str(HERE / "run_checked.py"), "--record", str(folder), "--timeout", str(args.timeout), "--"] + command,
                                env=env, capture_output=True, text=True)
        exit_code = status.returncode
        collect = subprocess.run([sys.executable, "-I", str(HERE / "f16_collect.py"), str(folder), "--only", "metal"], capture_output=True, text=True)
        metal = {"collected": collect.stdout.strip()}
        metal_json = folder / "metal.json"
        if metal_json.is_file():
            data = json.loads(metal_json.read_text())
            metal.update(unmatched=data.get("unmatched_count"), validation=len(data.get("validation", [])), gpu_feedback=len(data.get("gpu_feedback_failures", [])))
        else:
            metal.update(unmatched=0, validation=0, gpu_feedback=0)
        text = log.read_text(errors="replace") if log.is_file() else ""
    else:
        with open(log, "w") as handle:
            try:
                exit_code = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                exit_code = 124
        text = log.read_text(errors="replace")
    report = {}
    for candidate in (folder / "report.json", *folder.glob("*.json")):
        if candidate.name in ("metal.json", "record.json"):
            continue
        try:
            report = json.loads(candidate.read_text())
            if "gpu_allocations" in report:
                break
        except (OSError, ValueError):
            continue
    total, frames, later = parse_trace(text)
    # `--debug-meshlets-corrupt` runs (the forced-overflow rigs of ticket 38c and its controls) exit 1 by design: their check must FAIL.
    result = {"name": config["name"], "mode": args.mode, "validate": args.validate, "exit": exit_code, "seconds": round(time.time() - started, 1),
              "expect_exit": 1 if "--debug-meshlets-corrupt" in command else 0,
              "gpu_allocations": report.get("gpu_allocations"), "traced_after_main_loop": total, "first_frame": None if -1 in frames else frames.get(0, 0),
              "after_first_frame": None if -1 in frames else total - frames.get(0, 0), "by_frame": {str(k): v for k, v in sorted(frames.items())},
              "labels_first_frame": first_frame_labels(text), "labels_after_first_frame": later, "captures": capture_hashes(folder, args.keep_captures)}
    if metal is not None:
        result["metal"] = metal
    if args.window:
        result.update(window=args.window, **window_report(text, args.window))
        result["window_allocations"] = sum(result["labels_window"].values())
        result["window_failures"] = window_failures(result, args.window)
    return result


def compare(a_path, b_path):
    a = {r["name"]: r for r in json.loads(pathlib.Path(a_path).read_text())["results"]}
    b = {r["name"]: r for r in json.loads(pathlib.Path(b_path).read_text())["results"]}
    bad, same = [], 0
    for name in sorted(set(a) & set(b)):
        if a[name]["captures"] != b[name]["captures"]:
            bad.append(name)
        else:
            same += 1
    only = sorted(set(a) ^ set(b))
    print(f"compared {same + len(bad)} runs: {same} capture-identical, {len(bad)} different, {len(only)} in one sweep only")
    for name in bad:
        print(f"DIFFERENT: {name}")
    for name in only:
        print(f"ONLY IN ONE: {name}")
    return 0 if not bad and not only else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", nargs="?", type=pathlib.Path)
    parser.add_argument("out", nargs="?", type=pathlib.Path)
    parser.add_argument("--mode", choices=("frozen", "warmed", "twin"), default="frozen")
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--window", type=int, default=0, metavar="N",
                        help="frozen only: frames 0..N-1 are the engine's first-use window (their allocations are listed with labels); the run FAILS when any "
                             "allocation lands at a frame >= N, when the binary prints no frame index, or when the trace names fewer allocations than the report counts")
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--replay", type=pathlib.Path, help="add a sample of non-decal runs from this attempt-6 records.jsonl (select with --only replay.)")
    parser.add_argument("--exclude", action="append", default=[], help="drop the configurations whose name contains SUBSTRING (after --only / --ticket)")
    parser.add_argument("--all-runs", action="store_true", help="every distinct run of a rig, not only its first (one run per runner key)")
    parser.add_argument("--ticket", choices=sorted(TICKETS), action="append", default=[], help="the rigs of these tickets' runner keys (42: the clips)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--keep-captures", action="store_true")
    parser.add_argument("--strip-sequence", action="store_true", help="drop the 240-frame sequence capture of the clips (2.6 GB each, hashed then deleted)")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if not args.binary or not args.out:
        parser.error("BINARY and OUTDIR are required")
    if args.window < 0 or (args.window and args.mode != "frozen"):
        parser.error("--window N (N >= 1) belongs to --mode frozen: warmed and twin runs have no first-use window to judge")
    out_dir = args.out.resolve()
    binary = args.binary.resolve()
    configs = rig_configs(binary, out_dir) + clip_configs(binary, out_dir)
    if args.replay:
        configs += replay_configs(binary, out_dir, args.replay)
    if not args.all_runs and not args.only:
        configs = [c for c in configs if c["first"]]
    if args.only:
        configs = [c for c in configs if any((token[1:] == c["name"]) if token.startswith("@") else (token in c["name"]) for token in args.only)]
    if args.ticket:
        keep = set()
        for ticket in args.ticket:
            names = ticket_rigs(ticket)
            keep |= {c["name"] for c in configs if c["family"] == TICKETS[ticket] and (names is None or c["rig"] in names)}
        configs = [c for c in configs if c["name"] in keep]
    if args.exclude:
        configs = [c for c in configs if not any(token in c["name"] for token in args.exclude)]
    if args.list:
        for config in configs:
            print(config["name"])
        print(f"{len(configs)} configurations")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    results, failed = [], []
    for config in configs:
        result = run_one(config, args, out_dir)
        results.append(result)
        bad = result["exit"] != result["expect_exit"]
        if args.mode in ("warmed", "twin") and not args.validate:
            bad = bad or result["gpu_allocations"] != 0
        if args.validate:
            bad = bad or (result.get("metal", {}).get("unmatched", 0) != 0)
        if args.window:
            bad = bad or bool(result["window_failures"])
        if bad:
            failed.append(config["name"])
        extra = f" metal {result['metal']['unmatched']}/{result['metal']['validation']}" if "metal" in result else ""
        print(f"{'FAIL' if bad else 'ok  '} {config['name']}: exit {result['exit']} gpu_allocations {result['gpu_allocations']} "
              f"first frame {result['first_frame']} after {result['after_first_frame']}{extra} ({result['seconds']} s)", flush=True)
        if args.window:
            print(f"     first-use window (frames 0-{args.window - 1}): {result['window_allocations']} allocations: "
                  + "; ".join(f"{label} x{n}" for label, n in sorted(result["labels_window"].items(), key=lambda kv: (-kv[1], kv[0]))), flush=True)
            for reason in result["window_failures"]:
                print(f"     LATE: {reason}", flush=True)
        (out_dir / "results.json").write_text(json.dumps({"binary": str(binary), "mode": args.mode, "validate": args.validate,
                                                          "warmup": args.warmup, "results": results}, indent=1) + "\n")
    print(f"{'FAIL' if failed else 'PASS'}: {len(results)} runs, {len(failed)} failed" + (": " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
