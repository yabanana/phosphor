#!/usr/bin/env python3
"""The backend of the particle-ordering keys of tools/f16_keys/32.py (`particles-pool-orbit`, `@still`, ...).

  python3 -I tools/f16_particle_order_check.py BINARY OUTDIR RIG

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_particle_order_check.sh while it holds the GPU lock, so this
file takes no lock.  It runs ONE renderer process of the rig (TWO for `rt` and `overflow`: the plain `orbit` command into OUTDIR/base
first, whose order lists the second run must reproduce byte for byte) and judges the `PARTICLES` lines of the log, the report fields,
the dump of `--debug-particles-dump` (`pool-<f>.bin`, `order-<f>.bin`) and, for `sort-off` and `default`, the graph
(`default`, without --particle-sort, is sorted: its graph must hold `Particle order`).

  RIG  orbit | still | overflow | apple9 | rt | async | transients | late | late-async | budget | sort-off | default

The built-in control is `reference-front-to-back`: a Sorted check line must report `control M` with M > 0 whenever it has
more than one occupied slice K (the GPU list differs from the front-to-back reference), and a Sorted rig whose checks all have K <= 1
is an invalid run (the control would be void).

Exit status: 0 gate met, 1 gate failed, 2 usage (wrong arity, unknown rig, an extra argument), 3 invalid run (timeout, signal, a return
code or EXIT line that disagrees, fallback pipelines, no report, a malformed PARTICLES line, a forced Apple9 or overflow that is not
effective, a void control, a crash of this backend).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner
refuses exit 0 without it).
"""
from __future__ import annotations

import pathlib
import re
import sys
from array import array

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_run import EXIT_FAILED, EXIT_MET, InvalidRun, run_tool  # noqa: E402
import f16_check  # noqa: E402
from particle_run import (check_rig, field_failed, invalid_reason, is_count, parse_particles, remove_options, run_renderer,  # noqa: E402
                          scene_command)

TIMEOUT_SECONDS = 140  # per renderer process: two of them (rt, overflow) stay below the runner's 300 s
USAGE = "usage: f16_particle_order_check.py BINARY OUTDIR RIG"

# scene / frames / warmup / interval: the fixture of the rig; tokens: replaced in place or appended; remove: options deleted with their
# values; graph: `--dump-graph OUTDIR/graph.dot` appended; mode: sorted | identity | none (the sort field of the check lines);
# expected: how the check frames are derived.
def rig(scene="particles-pool/orbit=1", frames=600, warmup=0, interval=60, tokens=(), remove=(), graph=False, mode="sorted",
        expected="regular"):
    return {"scene": scene, "frames": frames, "warmup": warmup, "interval": interval, "tokens": list(tokens), "remove": remove, "graph": graph,
            "mode": mode, "expected": expected}


RIGS = {
    "orbit": rig(),
    "still": rig("particles-pool/orbit=1/pause=1", frames=630, interval=10),
    "overflow": rig(tokens=f16_check.OVERFLOW_ARGS),
    "apple9": rig(tokens=["--force-family", "apple9"]),
    "rt": rig(tokens=["--rt", "on"]),
    "async": rig(tokens=["--debug-async-compute"]),
    "transients": rig(tokens=["--debug-graph-transients"]),
    "late": rig("particles-pool-late", frames=472, warmup=128, interval=1, expected="from-first-step"),
    "late-async": rig("particles-pool-late", frames=472, warmup=128, remove=("--pipeline-sync",), expected="from-first-step"),
    "budget": rig("particles-budget", frames=384, warmup=128, interval=300, tokens=["--resolution", "1920x1080", "--particle-capacity", "65536"]),
    "sort-off": rig("particles-pool", interval=600, tokens=["--particle-sort", "off"], graph=True, mode="identity"),
    "default": rig("particles-pool", interval=600, remove=("--particle-sort",), graph=True),
}
BASE_RIGS = ("rt", "overflow")  # their second run must reproduce the plain orbit run's order lists
BASE_RIG = "orbit"
STILL_WINDOW = (409, 419, 429)  # the three checks of the paused window of `particles-pool/orbit=1/pause=1`
SLICES = 1024
POOL_RECORD_BYTES = 48


def build_command(binary, outdir, rig):
    """The rig tokens replace an option in place or are appended."""
    spec, out = RIGS[rig], pathlib.Path(outdir)
    command = scene_command(binary, spec["scene"], spec["frames"], spec["warmup"]) + [
        "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", str(spec["interval"]), "--debug-particles-dump", str(out / "dump")]
    command = remove_options(f16_check.replace_options(command, spec["tokens"]), spec["remove"])
    if spec["graph"]:
        command += ["--dump-graph", str(out / "graph.dot")]
    return command + ["--report", str(out / "report.json")]


def sort_field_of(check):
    sort = check["sort"]
    if sort is None:
        return None
    return "identity" if sort["identity"] else [sort["k"], sort["m"]]


# --- the verdicts ------------------------------------------------------------------------------------------------------------------


def expected_frames(rig, run):
    """The check frames of the rig, or None when they cannot be derived (a late rig without `particles.first_step_frame`)."""
    spec = RIGS[rig]
    total = spec["frames"] + spec["warmup"]
    interval = spec["interval"]
    if spec["expected"] == "from-first-step":
        first = run.particles("first_step_frame")
        if not is_count(first) or first < 0:
            return None
        return [f for f in range(first, total) if (f + 1) % interval == 0]
    return [f for f in range(total) if (f + 1) % interval == 0]


def brief(values, limit=8):
    shown = ", ".join(str(v) for v in values[:limit])
    return f"[{shown}{', ...' if len(values) > limit else ''}]"


def words_of(data):
    words = array("I")
    words.frombytes(data)
    if sys.byteorder != "little":
        words.byteswap()
    return list(words)


def order_problems(rig, dump, frames):
    """G4 on every check frame: the order file exists, has 4 x alive bytes and is a permutation (the identity for sort-off)."""
    spec = RIGS[rig]
    missing, wrong_size, wrong_words = [], [], []
    for frame in frames:
        pool = dump / f"pool-{frame}.bin"
        order = dump / f"order-{frame}.bin"
        if not pool.is_file() or pool.stat().st_size % POOL_RECORD_BYTES or not order.is_file():
            missing.append(frame)
            continue
        alive = pool.stat().st_size // POOL_RECORD_BYTES
        data = order.read_bytes()
        if len(data) != 4 * alive:
            wrong_size.append(frame)
            continue
        words = words_of(data)
        expected = list(range(alive))
        if (words != expected) if spec["mode"] == "identity" else (sorted(words) != expected):
            wrong_words.append(frame)
    reasons = []
    if missing:
        reasons.append(f"pool or order dump missing or unreadable for frames {brief(missing)}")
    if wrong_size:
        reasons.append(f"order file is not 4 x alive bytes for frames {brief(wrong_size)}")
    if wrong_words:
        what = "not the identity" if spec["mode"] == "identity" else "not a permutation of [0, alive)"
        reasons.append(f"order list is {what} for frames {brief(wrong_words)}")
    return reasons


def graph_has_pass(text, name):
    """True when the graph dump has a PASS node of that exact name.  src/rendergraph/graph_dump.cpp writes a pass as
    `p<N> [shape=box, label="<name>\\n<type>, <queue>...` and a resource as `r<N>_v<V> [shape=ellipse, label="<name>@<v>\\n...`, so a
    resource whose name starts with the pass name (`Particle order lists`) is not a match."""
    return re.search(r'^\s*p\d+ \[shape=box, label="' + re.escape(name) + r'\\n', text, re.M) is not None


def same_bytes(left, right):
    return left.is_file() and right.is_file() and left.read_bytes() == right.read_bytes()


def gate_reasons(rig, out, run, checks, summaries, base_out, compared):
    """The gate G1..G9 on a valid run; no reason = met.  The order files compared with the base run's are added to `compared`."""
    spec = RIGS[rig]
    report = run.report
    particles = report.get("particles") or {}
    dump = out / "dump"
    frames = [check["frame"] for check in checks]
    reasons = []
    expected = expected_frames(rig, run)
    if expected is None:
        reasons.append(f"particles.first_step_frame is {particles.get('first_step_frame')!r}: the check frames cannot be derived")
    elif not expected or frames != expected:
        reasons.append(f"check frames {brief(frames)}, expected {brief(expected)}")
    failing = [check["frame"] for check in checks if field_failed(check)]
    if failing:
        reasons.append(f"checks of the frames {brief(failing)} report FAIL")
    mode = spec["mode"]
    bad_sort = []
    for check in checks:
        sort = check["sort"]
        if mode == "none":
            ok = sort is None
        elif mode == "identity":
            ok = sort is not None and sort["identity"] and sort["state"] == "ok"
        else:
            ok = (sort is not None and not sort["identity"] and sort["state"] == "ok" and (sort["k"] <= 1 or sort["m"] > 0))
        if not ok:
            bad_sort.append(check["frame"])
    if bad_sort:
        what = {"none": "has a sort field", "identity": "is not `sort ok (identity)`",
                "sorted": "is not `sort ok (slices K, control M)` with M > 0 whenever K > 1"}[mode]
        reasons.append(f"the sort field {what} on the frames {brief(bad_sort)}")
    n = len(checks)
    if summaries != [(n, 0, "PASS")]:
        reasons.append(f"summary lines {summaries}, expected exactly one `PARTICLES checks {n} | failures 0 | PASS`")
    if particles.get("checks") != n or particles.get("check_failures") != 0:
        reasons.append(f"report particles.checks {particles.get('checks')!r} / check_failures {particles.get('check_failures')!r}, "
                       f"expected {n} / 0")
    if mode == "none":
        stray = sorted(path.name for path in dump.glob("order-*.bin"))
        if stray:
            reasons.append(f"order dump files without ordering: {brief(stray)}")
    else:
        reasons += order_problems(rig, dump, frames)
    sorted_rig = mode == "sorted"
    if particles.get("sorted") is not sorted_rig or particles.get("slices") != (SLICES if sorted_rig else 0):
        reasons.append(f"report particles.sorted {particles.get('sorted')!r} / slices {particles.get('slices')!r}, expected "
                       f"{sorted_rig} / {SLICES if sorted_rig else 0}")
    if rig == "still":
        for stem in ("order", "pool"):
            names = [f"{stem}-{f}.bin" for f in STILL_WINDOW]
            if not all(same_bytes(dump / names[0], dump / name) for name in names[1:]):
                reasons.append(f"{', '.join(names)} are not byte-identical (the histogram reset)")
    if base_out is not None:
        differing = []
        for frame in frames:
            name = f"order-{frame}.bin"
            compared.append(name)
            if not same_bytes(dump / name, base_out / "dump" / name):
                differing.append(frame)
        if differing:
            reasons.append(f"order lists differ from the base run (or are missing) on the frames {brief(differing)}")
    if spec["graph"]:
        graph = out / "graph.dot"
        text = graph.read_text(errors="replace") if graph.is_file() else None
        if text is None:
            reasons.append("graph.dot is missing")
        elif not graph_has_pass(text, "Particle step") or graph_has_pass(text, "Particle order") != (mode == "sorted"):
            reasons.append("graph.dot must contain `Particle step` and " + ("`Particle order`" if mode == "sorted" else "not `Particle order`"))
    if rig == "budget" and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0")
    if rig == "late-async":
        deferred = particles.get("deferred_frames_total")
        if not is_count(deferred) or deferred < 1:
            reasons.append(f"particles.deferred_frames_total is {deferred!r}, expected at least 1")
    return reasons


# --- the run -----------------------------------------------------------------------------------------------------------------------

def execute(binary, folder, rig, summary, label=""):
    """One renderer process of `folder` (the run of the rig without `label`, or its base): (run, check lines, summary lines), or InvalidRun."""
    spec = RIGS[rig]
    run = run_renderer(build_command(binary, folder, rig), folder, TIMEOUT_SECONDS)
    checks, summaries, _ = parse_particles(run.text)
    summary["returncode"] = run.returncode
    if not label:
        summary.update({"check_frames": [check["frame"] for check in checks], "sort_fields": [sort_field_of(check) for check in checks],
                        "failed_fields": sorted({name for check in checks for name, value in check["fields"].items() if value == "FAIL"}),
                        "summary_line": summaries == [(len(checks), 0, "PASS")]})
    reason = invalid_reason(run, TIMEOUT_SECONDS, rig == "apple9", spec["frames"] + spec["warmup"] if rig == "overflow" else None)
    slices = [check["sort"]["k"] for check in checks if check["sort"] is not None and not check["sort"]["identity"]]
    if reason is None and spec["mode"] == "sorted" and slices and max(slices) <= 1:
        reason = "every check has at most one occupied slice (K <= 1): the front-to-back control would be void"
    if reason:
        raise InvalidRun(label + reason)
    return run, checks, summaries


def run_rig(binary, outdir, rig, control, summary):
    out = pathlib.Path(outdir)
    summary.update({"returncode": None, "check_frames": [], "sort_fields": [], "failed_fields": [], "summary_line": False, "orders_compared": []})
    base_out = out / "base" if rig in BASE_RIGS else None
    if base_out is not None:
        execute(binary, base_out, BASE_RIG, summary, f"base run (the plain {BASE_RIG} command): ")
    run, checks, summaries = execute(binary, out, rig, summary)
    reasons = gate_reasons(rig, out, run, checks, summaries, base_out, summary["orders_compared"])
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def main(argv=None):
    return run_tool(argv, usage=USAGE, label="particle-order rig", check=lambda binary, rig, control: check_rig(RIGS, rig, control), run=run_rig)


if __name__ == "__main__":
    sys.exit(main())
