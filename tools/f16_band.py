#!/usr/bin/env python3
"""Sponza D2 band tool (F16 01a; owner H1, decision 13, directive A1): paired rotation of 5 replicas, order reversed every
replica, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute GPU p95 <= 16.67 ms, quiet gate; and, with the same rotation,
the per-feature budget deltas of decision 13 (`--scene-args FILE --statistic p50 --budget-ms X`, optionally `--pass NAME`).

  f16_band.py plan      --arm NAME=BINARY[,ARG...] ... [--replicas 5] [--scene-args FILE] [--sponza PATH] [--commands]
  f16_band.py run       --out DIR --arm ... [--control ARM] [--forbid-pass ARM=PASS] [--pass NAME] [--statistic p95|p50]
                        [--budget-ms X] [--band-ms 0.10] [--abs-ms 16.67] [--two-sided] [--estimator aba] [--rest 20]
  f16_band.py summarize --out DIR [--quiet FILE] [judging options of run]

Arms: two or more, `NAME=BINARY[,ARG...]` (the first arm is A, the reference; each other arm is compared with A).  The scene is the
D2 command (Sponza 1920x1080, visibility path, mesh geometry, RT shadows / ReSTIR / DDGI / RT reflections / RTAO, atmosphere, fog,
clouds, native upscaler, 256 frames after 128 warm-up) unless `--scene-args FILE` (one argument per line) replaces it.  The command of
a run is `BINARY SCENE-ARGS ARM-ARGS --report DIR/r<replica>-<arm>.json`.  <SPONZA> = `--sponza PATH`, default the main checkout's
assets/sponza/Sponza.gltf (first entry of `git worktree list --porcelain`).

Schedule: 5 replicas (default and minimum; `--replicas N` accepts only odd N >= 5): in each replica every arm runs once, the order is
reversed every even replica (A B, B A, A B, B A, A B), `--rest` seconds (20) between runs, the whole schedule inside ONE quiet-gate
window.  Per-replica delta = statistic(arm) - statistic(A); the value judged is the MEDIAN of the per-replica deltas (spread = max - min).
An arm declared with `--control` must be OUTSIDE the band: outside gives exit 1 (the tool reports the shift), inside gives exit 3.
`--estimator aba` prints the A0/B1/A2 estimator of tools/f15_costs.py (nearest A before and after each B run) next to it, never as the gate.

A run is valid only with exit 0 and the `EXIT 0` marker, gpu_allocations == 0, pipelines.measured.fallbackDraws == 0, archiveMisses == 0 and
meshlets.overflow_frames == 0 (0 when absent).  A disturbed quiet-gate window makes the result VOID (never interpreted, exit 7).
`--forbid-pass ARM=PASS` (repeatable): a report of ARM that lists PASS is invalid (exit 6); with `--pass PASS` that arm contributes 0 ms
for it, any other arm whose report lacks PASS is invalid.  `--pass NAME` (repeatable) judges the named pass's gpu_ms instead of the
frame GPU time (p50 or p95 per `--statistic`).  With `--budget-ms X` the judged median delta must be <= X (otherwise `--band-ms`, 0.10,
one-sided; `--two-sided` judges the absolute value).  The absolute limit (`--abs-ms`, default 16.67 ms on the median of A's p95) applies
to the frame GPU p95 of the D2 default scene only (no --pass, no --budget-ms, no --scene-args) unless `--abs-ms` is given.
memory.categories.<name>.bytes_max is printed per arm and as a delta in MiB when the reports carry it (schema 13).

Tiny-rig judging (F16 closure round, 24.22.a8; every option optional and stored with the window, so `summarize` repeats it):
`--sum-passes` judges the `--pass` values as ONE row, the sum of their per-run statistics (decision 13's "the pass is present": the
exclusive GPU time of the units, an arm that must not list them contributes 0); `--with-frame` judges the frame GPU time too, in
the same window; `--memory-budget-mib X` judges the median over replicas of the summed `memory.categories.*.bytes_max` delta against X MiB;
`--aa ARM` (repeatable) names an A/A arm (a second copy of the A arm): it is never judged against the budget, and |ARM - A| >= limit / 3
on a judged row (ticket 45's noise rule) makes the window VOID (exit 7: the clock state or the machine moved between the runs);
`--controls-apart` keeps a detected `--control` arm out of the verdict (exit 0 means "every real arm met AND every control was
detected"; a control inside still gives exit 3): a control shifts the frame GPU time by construction, so with `--with-frame` it is judged
on the frame row only and printed (no verdict) on the pass rows.

Directive R27: a timing window never presents to the display.  Every run command must carry `--offscreen` (scene or arm argument),
otherwise `plan` and `run` refuse with exit 2 (`--allow-windowed` lifts it for a deliberate windowed experiment).  A windowed run is paced
by the display (120 fps while it is on screen, 700-850 fps when it is not: the same rig moved its frame rate by 7x inside one window),
which moves the GPU clock state, and every present is work for WindowServer: 24.22.a8 was VOID three times on WindowServer 50-57 %.

Directive R18: timing arms never carry debug checks.  An arm or scene argument naming a self-check or a corruption is refused with exit 2:
--debug-particles, --debug-particles-dump, --debug-decals, --debug-meshlets, --debug-gpu-scene, --debug-lighting, --debug-rt,
--debug-lobe-guide, every --debug-*-corrupt, and --debug-opaque-depth N with N <= frames + warmup.  Presence-forcing flags that run
no check stay allowed (--debug-gpu-cost, --debug-opaque-pyramid, --debug-oit-burst, --debug-opaque-depth N beyond the run).

Exit codes (tools/f15_check.py:189-198 plus one): 0 band (or budget) met, 1 exceeded, 2 usage (incl. a refused check argument),
3 a --control arm is inside the band, 4 GPU busy (lock held or another GPU process runs; tools/gpu_lock.py), 5 internal,
6 invalid run, 7 void (disturbed window), 75 no quiet window.

Lock: `run` holds tools/gpu_lock.py `hold(blocking=False)`: standalone it takes the flock on /tmp/phosphor-gpu-verification.lock
(F16_GPU_LOCK_FILE overrides), under `tools/heavy_lock.py run --weight 2` (F16_HEAVY_LOCK_WEIGHT=2) it takes none.
Test-only variable F16_BAND_TEST_NO_REVERSE=1: `plan` keeps every replica in the arm order (the negative control of the schedule test,
tools/test_f16_band.py); never set it for a measurement.
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_lock  # noqa: E402
import quiet_gate  # noqa: E402

HERE = Path(__file__).resolve().parent
EXIT_OK, EXIT_EXCEEDED, EXIT_USAGE, EXIT_CONTROL_INSIDE, EXIT_BUSY, EXIT_INTERNAL, EXIT_INVALID, EXIT_VOID = range(8)
EXIT_NO_WINDOW = 75

DEFAULT_BAND_MS = 0.10
DEFAULT_ABS_MS = 16.67
NOISE_DIVISOR = 3  # ticket 45's A/A rule (tools/f16_costs.py): |A/A - A| must stay below the limit / 3
MIB = 1048576
MIN_REPLICAS = 5
SENTINEL_SKY = "Physical sky and aerial perspective"
SENTINEL_REFLECTION = "F13 reflection sample 0"
SENTINEL_KNOWN_COST = "Known cost"  # --debug-gpu-cost: the clock sentinel of a tiny rig (same cost in every arm of a window)
SPONZA_TOKEN = "<SPONZA>"

D2_SCENE_ARGS = (
    "--scene " + SPONZA_TOKEN + " --bench 4 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir "
    "--gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on "
    "--clouds on --post --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui --no-vsync "
    "--resolution 1920x1080 --frames 256 --warmup 128 --gpu-timing-serial --day-length 64").split()
D2_FRAMES, D2_WARMUP = 256, 128

REFUSED_FLAGS = frozenset(("--debug-particles", "--debug-particles-dump", "--debug-decals", "--debug-meshlets", "--debug-gpu-scene",
                           "--debug-lighting", "--debug-rt", "--debug-lobe-guide"))
CORRUPT_FLAG = re.compile(r"^--debug-.*-corrupt$")
ARM_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
REPORT_FILE = re.compile(r"^r(\d+)-(.+)\.json$")


class Usage(Exception):
    pass


class Invalid(Exception):
    pass


# --- arms, schedule, commands --------------------------------------------------------------------------------------------------

def parse_arm(text):
    name, equals, rest = text.partition("=")
    pieces = rest.split(",")
    if not equals or not ARM_NAME.match(name) or not pieces[0]:
        raise Usage(f"bad --arm {text!r}: NAME=BINARY[,ARG...]")
    return {"name": name, "binary": pieces[0], "args": [p for p in pieces[1:] if p != ""]}


def parse_arms(texts):
    arms = [parse_arm(t) for t in texts]
    if len(arms) < 2:
        raise Usage("at least two --arm are required")
    names = [a["name"] for a in arms]
    if len(set(names)) != len(names):
        raise Usage("arm names must be distinct")
    return arms


def check_replicas(replicas):
    if replicas < MIN_REPLICAS or replicas % 2 == 0:
        raise Usage(f"--replicas must be odd and at least {MIN_REPLICAS} (got {replicas})")


def plan_schedule(names, replicas):
    """[(replica number from 1, [arm names in run order])]: every arm once per replica, order reversed every even replica."""
    check_replicas(replicas)
    keep_order = os.environ.get("F16_BAND_TEST_NO_REVERSE") == "1"
    rows = []
    for replica in range(1, replicas + 1):
        order = list(names)
        if replica % 2 == 0 and not keep_order:
            order.reverse()
        rows.append((replica, order))
    return rows


def split_flag(token):
    flag, equals, value = token.partition("=")
    return (flag, value if equals else None) if token.startswith("--") else (None, None)


def last_int_flag(tokens, name):
    value = None
    for index, token in enumerate(tokens):
        flag, inline = split_flag(token)
        if flag == name:
            raw = inline if inline is not None else (tokens[index + 1] if index + 1 < len(tokens) else None)
            try:
                value = int(raw)
            except (TypeError, ValueError):
                value = None
    return value


def refused_argument(tokens, frames, warmup):
    """Why a token list is refused by directive R18, or None."""
    for index, token in enumerate(tokens):
        flag, inline = split_flag(token)
        if flag is None:
            continue
        if flag in REFUSED_FLAGS or CORRUPT_FLAG.match(flag):
            return f"{flag} runs a self-check or a corruption; timing arms never carry debug checks (R18)"
        if flag == "--debug-opaque-depth":
            raw = inline if inline is not None else (tokens[index + 1] if index + 1 < len(tokens) else None)
            try:
                period = int(raw)
            except (TypeError, ValueError):
                return "--debug-opaque-depth needs an integer period"
            if frames is None or warmup is None:
                return "--debug-opaque-depth needs --frames and --warmup in the scene arguments to prove the check lies beyond the run"
            if period <= frames + warmup:
                return f"--debug-opaque-depth {period} runs a check inside the window (frames + warmup = {frames + warmup}) (R18)"
    return None


def check_offscreen(scene_tokens, arms, allow_windowed=False):
    """Directive R27: every run command of a timing window carries --offscreen (no present, no display pacing, no compositor load)."""
    if allow_windowed:
        return
    for arm in arms:
        tokens = scene_tokens + arm["args"]
        if not any(split_flag(token)[0] == "--offscreen" for token in tokens):
            raise Usage(f"arm {arm['name']} presents to a window (no --offscreen): the display paces it and WindowServer composites every "
                        "present, so the window is void or biased (directive R27; --allow-windowed lifts it)")


def read_scene_tokens(scene_args_file):
    if scene_args_file is None:
        return list(D2_SCENE_ARGS)
    try:
        lines = Path(scene_args_file).read_text().splitlines()
    except OSError as problem:
        raise Usage(f"cannot read --scene-args {scene_args_file}: {problem}")
    return [line.strip() for line in lines if line.strip()]


def check_r18(scene_tokens, arms):
    scene_frames, scene_warmup = last_int_flag(scene_tokens, "--frames"), last_int_flag(scene_tokens, "--warmup")
    reason = refused_argument(scene_tokens, scene_frames, scene_warmup)
    if reason:
        raise Usage(f"scene arguments refused: {reason}")
    for arm in arms:
        frames = last_int_flag(scene_tokens + arm["args"], "--frames")
        warmup = last_int_flag(scene_tokens + arm["args"], "--warmup")
        reason = refused_argument(arm["args"], frames, warmup)
        if reason:
            raise Usage(f"arm {arm['name']} refused: {reason}")


def default_sponza():
    try:
        done = subprocess.run(["git", "-C", str(HERE), "worktree", "list", "--porcelain"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in done.stdout.splitlines():
        if line.startswith("worktree "):
            return Path(line[len("worktree "):]) / "assets" / "sponza" / "Sponza.gltf"
    return None


def resolve_scene(args, scene_tokens):
    """Scene tokens with <SPONZA> replaced (D2 default only); the sponza path or None."""
    if args.scene_args is not None:
        return scene_tokens, None
    sponza = Path(args.sponza) if args.sponza else default_sponza()
    if sponza is None:
        raise Usage("cannot find the main checkout's assets/sponza/Sponza.gltf; pass --sponza PATH")
    return [str(sponza) if t == SPONZA_TOKEN else t for t in scene_tokens], sponza


def command_for(arm, scene_tokens, report_path):
    return [arm["binary"]] + scene_tokens + arm["args"] + ["--report", str(report_path)]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- reports -------------------------------------------------------------------------------------------------------------------

def pass_table(report):
    return {p.get("name"): p.get("gpu_ms", {}) for p in report.get("passes", []) if isinstance(p, dict)}


def validate_report(report, forbidden):
    """Reasons a report makes its run invalid (empty list = valid); `forbidden` = pass names this arm must not list."""
    problems = []
    if report.get("gpu_allocations") != 0:
        problems.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0")
    measured = report.get("pipelines", {}).get("measured") if isinstance(report.get("pipelines"), dict) else None
    if not isinstance(measured, dict):
        problems.append("no pipelines.measured in the report")
    else:
        if measured.get("fallbackDraws") != 0:
            problems.append(f"fallbackDraws is {measured.get('fallbackDraws')!r}, expected 0")
        if measured.get("archiveMisses") != 0:
            problems.append(f"archiveMisses is {measured.get('archiveMisses')!r}, expected 0")
    overflow = report.get("meshlets", {}).get("overflow_frames", 0) if isinstance(report.get("meshlets"), dict) else 0
    if overflow != 0:
        problems.append(f"meshlets.overflow_frames is {overflow!r}, expected 0")
    if not isinstance(report.get("gpu_ms"), dict) or "p50" not in report["gpu_ms"] or "p95" not in report["gpu_ms"]:
        problems.append("no gpu_ms p50 / p95 in the report")
    names = pass_table(report)
    for name in sorted(forbidden):
        if name in names:
            problems.append(f"the report lists the forbidden pass {name!r}")
    return problems


def statistic_value(report, statistic, pass_name, arm_forbids):
    if pass_name is None:
        return float(report["gpu_ms"][statistic])
    table = pass_table(report)
    if pass_name in table:
        return float(table[pass_name][statistic])
    if pass_name in arm_forbids:
        return 0.0
    raise Invalid(f"pass {pass_name!r} is absent from a report and not declared absent with --forbid-pass")


def row_value(report, statistic, names, arm_forbids):
    """The value a judged row takes in one report: the frame GPU time (names None) or the sum of the named passes' statistic."""
    if names is None:
        return statistic_value(report, statistic, None, arm_forbids)
    return sum(statistic_value(report, statistic, name, arm_forbids) for name in names)


def fmt(value, spec=".3f"):
    return "n/a" if value is None else format(value, spec)


def run_line(label, report):
    names = pass_table(report)
    sky = names.get(SENTINEL_SKY, {}).get("p95")
    refl = names.get(SENTINEL_REFLECTION, {})
    gpu, frame = report.get("gpu_ms", {}), report.get("frame_ms", {})
    known = names.get(SENTINEL_KNOWN_COST, {}).get("p50")
    return (f"{label} gpu p50 {fmt(gpu.get('p50'), '.2f')} p95 {fmt(gpu.get('p95'), '.2f')} frame p95 {fmt(frame.get('p95'), '.2f')} "
            f"alloc {report.get('gpu_allocations')} | sky p95 {fmt(sky)} | refl0 p50 {fmt(refl.get('p50'))} p95 {fmt(refl.get('p95'))}"
            + ("" if known is None else f" | known p50 {fmt(known)}"))


def memory_bytes(report):
    memory = report.get("memory")
    categories = memory.get("categories") if isinstance(memory, dict) else None
    if not isinstance(categories, dict):
        return {}
    return {name: float(v["bytes_max"]) for name, v in categories.items() if isinstance(v, dict) and "bytes_max" in v}


# --- judging -------------------------------------------------------------------------------------------------------------------

def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as problem:
        raise Invalid(f"cannot read {path}: {problem}")


def discover(out):
    """({arm: {replica: report path}}, meta dict) of an output folder."""
    found = {}
    for path in sorted(Path(out).iterdir()):
        match = REPORT_FILE.match(path.name)
        if match:
            found.setdefault(match.group(2), {})[int(match.group(1))] = path
    meta_path = Path(out) / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    return found, meta


def quiet_verdict(path, default_path):
    """(exit code or None, lines) from a quiet-gate record."""
    record_path = Path(path) if path else default_path
    if not record_path.exists():
        return None, ["quiet: no record (window not checked)"]
    record = read_json(record_path)
    if record.get("ran") is False:
        return EXIT_NO_WINDOW, ["quiet: the gate found no quiet window; nothing was measured"]
    if record.get("disturbed"):
        lines = [f"VOID: the window was disturbed (busy_seen: {', '.join(record.get('busy_seen', [])) or 'load only'}; "
                 f"load max {record.get('load_max')}); the result is never interpreted"]
        who = quiet_gate.attribution(record)
        if who:
            lines.append(f"  attribution: {who}")
        return EXIT_VOID, lines
    return None, [f"quiet: window not disturbed (load max {record.get('load_max')}, waited {record.get('waited_s')} s)"]


def aba_estimates(sequence, a, b, values):
    """B - mean(nearest A before, nearest A after) for every B run of the chronological sequence [(replica, arm)]."""
    estimates = []
    for index, (replica, arm) in enumerate(sequence):
        if arm != b:
            continue
        before = next((values[(r, x)] for r, x in reversed(sequence[:index]) if x == a), None)
        after = next((values[(r, x)] for r, x in sequence[index + 1:] if x == a), None)
        if before is not None and after is not None:
            estimates.append(values[(replica, b)] - (before + after) / 2)
    return estimates


def summarize_dir(out, opts, quiet_path=None):
    """Judge an output folder; prints the summary; returns the exit code."""
    found, meta = discover(out)
    quiet_code, quiet_lines = quiet_verdict(quiet_path, Path(out) / "quiet.json")
    for line in quiet_lines:
        print(line)
    if quiet_code is not None:
        return quiet_code
    if not found:
        print("no reports in the output folder")
        return EXIT_INVALID
    order = [n for n in meta.get("order", []) if n in found] or sorted(found)
    if set(order) != set(found):
        order += sorted(set(found) - set(order))
    judge = meta.get("judge", {})

    def pick(key, default):
        value = getattr(opts, key, None)
        unset = value is None or value is False or (isinstance(value, list) and not value)
        if not unset:
            return value
        stored = judge.get(key)
        return default if stored is None else stored

    statistic = pick("statistic", "p95")
    passes = list(pick("passes", []))
    budget = pick("budget_ms", None)
    band = pick("band_ms", DEFAULT_BAND_MS)
    two_sided = bool(pick("two_sided", False))
    controls = set(pick("control", []))
    estimator = pick("estimator", None)
    abs_ms = pick("abs_ms", None)
    sum_passes = bool(pick("sum_passes", False))
    with_frame = bool(pick("with_frame", False))
    memory_budget = pick("memory_budget_mib", None)
    aa_arms = set(pick("aa", []))
    controls_apart = bool(pick("controls_apart", False))
    forbid_specs = list(pick("forbid_pass", []))
    forbid = {name: set() for name in order}
    for spec in forbid_specs:
        arm, equals, name = spec.partition("=")
        if not equals or arm not in forbid or not name:
            print(f"refused: --forbid-pass {spec!r} must be ARM=PASS with a known arm")
            return EXIT_USAGE
        forbid[arm].add(name)
    for arm in controls:
        if arm not in found or arm == order[0]:
            print(f"refused: --control {arm!r} must name an arm other than the first")
            return EXIT_USAGE
    for arm in aa_arms:
        if arm not in found or arm == order[0] or arm in controls:
            print(f"refused: --aa {arm!r} must name an arm other than the first that is not a control")
            return EXIT_USAGE
    if (sum_passes or with_frame) and not passes:
        print("refused: --sum-passes / --with-frame need at least one --pass")
        return EXIT_USAGE
    scene_args = bool(meta.get("scene_args", False))
    replica_sets = [set(found[n]) for n in order]
    replicas = sorted(replica_sets[0])
    if any(s != replica_sets[0] for s in replica_sets) or len(replicas) < MIN_REPLICAS:
        print(f"invalid: incomplete schedule (replicas per arm: {[len(s) for s in replica_sets]}, need {MIN_REPLICAS} each, equal)")
        return EXIT_INVALID
    reports, problems = {}, []
    for name in order:
        for replica in replicas:
            try:
                report = read_json(found[name][replica])
            except Invalid as problem:
                problems.append(f"r{replica}-{name}: {problem}")
                continue
            reports[(replica, name)] = report
            problems += [f"r{replica}-{name}: {p}" for p in validate_report(report, forbid[name])]
    if problems:
        print("invalid run(s), the result is not interpreted:")
        for line in problems[:20]:
            print(f"  {line}")
        return EXIT_INVALID

    print(f"arms: {' '.join(order)}   replicas: {' '.join(map(str, replicas))}   statistic: {statistic}"
          + (f"   passes: {', '.join(passes)}" if passes else ""))
    for replica in replicas:
        for name in order:
            print("  " + run_line(f"r{replica}-{name}", reports[(replica, name)]))

    a = order[0]
    if passes and sum_passes:
        rows = [("pass sum " + " + ".join(repr(p) for p in passes), tuple(passes))]
    elif passes:
        rows = [(f"pass {p!r}", (p,)) for p in passes]
    else:
        rows = [("frame GPU time", None)]
    if with_frame:
        rows.insert(0, ("frame GPU time", None))
    has_frame_row = any(names is None for _, names in rows)
    limit = budget if budget is not None else band
    limit_kind = "budget" if budget is not None else "band"
    exceeded, control_inside, noisy = False, False, False
    try:
        for label, names in rows:
            values = {(r, n): row_value(reports[(r, n)], statistic, names, forbid[n]) for r in replicas for n in order}
            print(f"{label} ({statistic}): " + ", ".join(
                f"{n} median {statistics.median(values[(r, n)] for r in replicas):.3f} "
                f"(min {min(values[(r, n)] for r in replicas):.3f} max {max(values[(r, n)] for r in replicas):.3f})" for n in order))
            for b in order[1:]:
                deltas = [values[(r, b)] - values[(r, a)] for r in replicas]
                median = statistics.median(deltas)
                judged = abs(median) if two_sided else median
                inside = judged <= limit
                print(f"  delta {b} - {a}, per replica: " + " ".join(f"{d:+.3f}" for d in deltas))
                print(f"  median delta ({b} - {a}): {median:+.3f} ms; spread (max-min): {max(deltas) - min(deltas):.3f} ms; "
                      f"{limit_kind} {limit:.3f} ms{' (two-sided)' if two_sided else ''}")
                if b in aa_arms:
                    noise_limit = limit / NOISE_DIVISOR
                    within = abs(median) < noise_limit
                    print(f"  A/A {b} - {a}: {median:+.3f} ms against the noise limit {noise_limit:.3f} ms (limit / {NOISE_DIVISOR}): "
                          f"{'within' if within else 'NOISY'}")
                    noisy |= not within
                elif b in controls:
                    if controls_apart and has_frame_row and names is not None:
                        print(f"  control {b}: {median:+.3f} ms on this row (printed, not judged: a control shifts the frame GPU time)")
                        continue
                    print(f"  verdict {b} (control): {'inside the ' + limit_kind + ' (the control did not shift the statistic)' if inside else 'outside the ' + limit_kind + ' (detected, as it must be)'}")
                    control_inside |= inside
                    exceeded |= (not inside) and not controls_apart
                else:
                    print(f"  verdict {b}: {'met' if inside else 'exceeded'} ({judged:+.3f} against {limit:.3f} ms)")
                    exceeded |= not inside
            if estimator == "aba":
                sequence = [(r, n) for r, order_r in plan_schedule(order, len(replicas)) for n in order_r]
                for b in order[1:]:
                    estimates = aba_estimates(sequence, a, b, values)
                    if estimates:
                        print(f"  ABA estimator ({b} - {a}): median {statistics.median(estimates):+.3f} ms over {len(estimates)} B runs")
    except Invalid as problem:
        print(f"invalid: {problem}")
        return EXIT_INVALID

    absolute_applies = abs_ms is not None or (statistic == "p95" and not passes and budget is None and not scene_args)
    if absolute_applies:
        limit_abs = DEFAULT_ABS_MS if abs_ms is None else abs_ms
        a_median = statistics.median(float(reports[(r, a)]["gpu_ms"]["p95"]) for r in replicas)
        met = a_median <= limit_abs
        print(f"absolute: GPU p95 of {a} median {a_median:.3f} ms against {limit_abs:.2f} ms: {'met' if met else 'exceeded'}")
        exceeded |= not met

    memory = {n: {} for n in order}
    for n in order:
        per_category = {}
        for r in replicas:
            for category, value in memory_bytes(reports[(r, n)]).items():
                per_category.setdefault(category, []).append(value)
        memory[n] = {c: statistics.median(v) for c, v in per_category.items()}
    for category in sorted(set().union(*[set(m) for m in memory.values()])):
        cells = ", ".join(f"{n} {memory[n][category] / 1048576:.2f} MiB" for n in order if category in memory[n])
        deltas = ", ".join(f"{b} {(memory[b][category] - memory[a][category]) / 1048576:+.2f} MiB"
                           for b in order[1:] if category in memory[b] and category in memory[a])
        print(f"memory {category}: {cells}" + (f"; delta vs {a}: {deltas}" if deltas else ""))

    if memory_budget is not None:
        judged_arms = [b for b in order[1:] if b not in aa_arms and b not in controls]
        for b in judged_arms:
            if not all(memory_bytes(reports[(r, n)]) for r in replicas for n in (a, b)):
                print(f"invalid: --memory-budget-mib needs memory.categories in every report of {a} and {b}")
                return EXIT_INVALID
            deltas = [sum(memory_bytes(reports[(r, b)]).values()) - sum(memory_bytes(reports[(r, a)]).values()) for r in replicas]
            median = statistics.median(deltas) / MIB
            met = median <= memory_budget
            print(f"memory total delta ({b} - {a}): median {median:+.2f} MiB over the categories; budget {memory_budget:g} MiB: "
                  f"{'met' if met else 'exceeded'}")
            exceeded |= not met

    if noisy:
        print("result: VOID (A/A noise): the A/A arm moved by the noise limit or more, so the clock state or the machine moved "
              "between the runs of this window; its verdicts are not interpreted (exit 7)")
        return EXIT_VOID
    if control_inside:
        print("result: a control arm is inside the band (exit 3)")
        return EXIT_CONTROL_INSIDE
    print(f"result: {'exceeded' if exceeded else 'met'}")
    return EXIT_EXCEEDED if exceeded else EXIT_OK


# --- commands ------------------------------------------------------------------------------------------------------------------

def cmd_plan(args):
    arms = parse_arms(args.arm)
    scene_tokens = read_scene_tokens(args.scene_args)
    check_r18(scene_tokens, arms)
    check_offscreen(scene_tokens, arms, args.allow_windowed)
    rows = plan_schedule([a["name"] for a in arms], args.replicas)
    if args.commands:
        scene_tokens, _ = resolve_scene(args, scene_tokens)
    by_name = {a["name"]: a for a in arms}
    print(f"plan: {len(rows)} replicas, {len(arms)} arms, {args.rest:g} s rest between runs")
    for replica, order in rows:
        print(f"replica {replica}: {' '.join(order)}")
        if args.commands:
            for name in order:
                print(f"  {name}: " + " ".join(command_for(by_name[name], scene_tokens, Path(f"<OUT>/r{replica}-{name}.json"))))
    return EXIT_OK


def judge_options(args):
    return {"statistic": args.statistic, "passes": args.passes, "budget_ms": args.budget_ms, "band_ms": args.band_ms,
            "abs_ms": args.abs_ms, "two_sided": args.two_sided, "control": args.control, "estimator": args.estimator,
            "forbid_pass": args.forbid_pass, "sum_passes": args.sum_passes, "with_frame": args.with_frame,
            "memory_budget_mib": args.memory_budget_mib, "aa": args.aa, "controls_apart": args.controls_apart}


def cmd_run(args):
    if args.out is None:
        raise Usage("run needs --out DIR")
    arms = parse_arms(args.arm)
    scene_tokens = read_scene_tokens(args.scene_args)
    check_r18(scene_tokens, arms)
    check_offscreen(scene_tokens, arms, args.allow_windowed)
    rows = plan_schedule([a["name"] for a in arms], args.replicas)
    scene_tokens, sponza = resolve_scene(args, scene_tokens)
    for arm in arms:
        path = Path(arm["binary"])
        if not (path.is_file() and os.access(path, os.X_OK)):
            raise Usage(f"arm {arm['name']}: {arm['binary']} is not an executable file")
    if sponza is not None and not sponza.is_file():
        raise Usage(f"scene file {sponza} does not exist (pass --sponza PATH)")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise Usage(f"output folder {out} is not empty (a schedule runs inside one quiet window and is never resumed)")
    by_name = {a["name"]: a for a in arms}
    allow = {x for x in args.allow.split(",") if x}
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(gpu_lock.hold(blocking=False))
            report = {}
            window = quiet_gate.wait_quiet(args.max_load, args.settle, args.gate_timeout, allow, args.interval, report=report)
            if window is None:
                quiet_gate.write_record(out / "quiet.json", {"ran": False, "reason": "no quiet window", "load": report.get("load"),
                                                             "busy": report.get("busy")})
                print("no quiet window: the machine never stayed quiet; nothing was measured")
                return EXIT_NO_WINDOW
            out.mkdir(parents=True, exist_ok=True)
            meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "load": [round(x, 2) for x in os.getloadavg()],
                    "order": [a["name"] for a in arms], "replicas": args.replicas, "scene_args": args.scene_args is not None,
                    "scene_tokens": scene_tokens, "sponza": str(sponza) if sponza else None,
                    "sponza_sha256": sha256_file(sponza) if sponza else None, "rest_s": args.rest, "judge": judge_options(args),
                    "schedule": [[r, o] for r, o in rows],
                    "arms": {a["name"]: {"binary": a["binary"], "args": a["args"], "sha256": sha256_file(a["binary"])} for a in arms}}
            (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
            sampler = quiet_gate.Window(args.max_load, args.interval).start()
            status = EXIT_OK
            try:
                status = execute(args, out, rows, by_name, scene_tokens, sampler)
            finally:
                record = {"cmd": ["f16_band.py", "run"], "ran": True, "waited_s": window["waited_s"],
                          "load_before": window["load_before"], "exit": status}
                record.update(sampler.stop())
                quiet_gate.write_record(out / "quiet.json", record)
    except gpu_lock.GpuBusy as problem:
        print(f"GPU busy: {problem}", file=sys.stderr)
        return EXIT_BUSY
    if status != EXIT_OK:
        return status
    return summarize_dir(out, args)


def execute(args, out, rows, by_name, scene_tokens, sampler=None):
    forbid = {}
    for spec in args.forbid_pass:
        arm, _, name = spec.partition("=")
        forbid.setdefault(arm, set()).add(name)
    total = sum(len(order) for _, order in rows)
    done = 0
    for replica, order in rows:
        for name in order:
            try:
                gpu_lock.require_idle()
            except gpu_lock.GpuBusy as problem:
                print(f"GPU busy: {problem}", file=sys.stderr)
                return EXIT_BUSY
            label = f"r{replica}-{name}"
            report_path, log_path = out / f"{label}.json", out / f"{label}.log"
            command = command_for(by_name[name], scene_tokens, report_path)
            if sampler is not None:
                sampler.run_started()
            try:
                with open(log_path, "w") as log:
                    try:
                        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
                    except subprocess.TimeoutExpired:
                        print(f"invalid run {label}: no exit within {args.timeout:g} s")
                        return EXIT_INVALID
                    except OSError as problem:
                        print(f"invalid run {label}: cannot start {command[0]}: {problem}")
                        return EXIT_INVALID
            finally:
                if sampler is not None:
                    sampler.run_finished()
            lines = [line for line in log_path.read_text(errors="replace").splitlines() if line.strip()]
            problems = []
            if code != 0:
                problems.append(f"exit code {code}")
            if not lines or lines[-1].strip() != "EXIT 0":
                problems.append("the log does not end with the EXIT 0 marker")
            data = None
            if report_path.exists():
                try:
                    data = json.loads(report_path.read_text())
                except ValueError:
                    problems.append("the report is not valid JSON")
            else:
                problems.append("no report written")
            if data is not None:
                problems += validate_report(data, forbid.get(name, set()))
            if problems:
                print(f"invalid run {label}: " + "; ".join(problems))
                return EXIT_INVALID
            done += 1
            print(f"{run_line(label, data)} | load {os.getloadavg()[0]:.2f}", flush=True)
            if done < total and args.rest > 0:
                time.sleep(args.rest)
    return EXIT_OK


def cmd_summarize(args):
    if args.out is None:
        raise Usage("summarize needs --out DIR")
    out = Path(args.out)
    if not out.is_dir():
        raise Usage(f"{out} is not a folder")
    return summarize_dir(out, args, args.quiet)


def build_parser():
    parser = argparse.ArgumentParser(prog="f16_band.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["plan", "run", "summarize"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm", action="append", default=[], metavar="NAME=BINARY[,ARG...]")
    parser.add_argument("--replicas", type=int, default=MIN_REPLICAS)
    parser.add_argument("--scene-args", type=Path, help="file, one argument per line: replaces the D2 scene arguments")
    parser.add_argument("--sponza", type=Path)
    parser.add_argument("--commands", action="store_true", help="plan: print the command of every run")
    parser.add_argument("--statistic", choices=["p50", "p95"], default=None)
    parser.add_argument("--pass", dest="passes", action="append", default=[], metavar="NAME")
    parser.add_argument("--budget-ms", type=float, default=None)
    parser.add_argument("--band-ms", type=float, default=None)
    parser.add_argument("--abs-ms", type=float, default=None)
    parser.add_argument("--two-sided", action="store_true")
    parser.add_argument("--control", action="append", default=[], metavar="ARM")
    parser.add_argument("--forbid-pass", action="append", default=[], metavar="ARM=PASS")
    parser.add_argument("--estimator", choices=["aba"], default=None)
    parser.add_argument("--sum-passes", action="store_true", help="judge the --pass values as one row, the sum of the passes")
    parser.add_argument("--with-frame", action="store_true", help="with --pass: judge the frame GPU time in the same window too")
    parser.add_argument("--memory-budget-mib", type=float, default=None, help="judge the summed memory.categories bytes_max delta")
    parser.add_argument("--aa", action="append", default=[], metavar="ARM",
                        help="an A/A arm: never judged against the budget, void when |ARM - A| >= limit / 3")
    parser.add_argument("--controls-apart", action="store_true",
                        help="a detected --control arm does not make the exit code 1 (exit 0: real arms met and controls detected)")
    parser.add_argument("--allow-windowed", action="store_true", help="lift directive R27 (--offscreen is required in every run command)")
    parser.add_argument("--quiet", type=Path, help="summarize: quiet-gate record (default OUT/quiet.json)")
    parser.add_argument("--rest", type=float, default=20.0, help="seconds of rest between runs")
    parser.add_argument("--timeout", type=float, default=1200.0, help="seconds allowed to one run")
    parser.add_argument("--settle", type=float, default=30.0, help="quiet gate: seconds without a busy process before the start")
    parser.add_argument("--max-load", type=float, default=4.0)
    parser.add_argument("--gate-timeout", type=float, default=5400.0, help="quiet gate: seconds to wait for a window (exit 75)")
    parser.add_argument("--interval", type=float, default=2.0, help="quiet gate sampling period in seconds")
    parser.add_argument("--allow", default="", help="quiet gate: COMM[,COMM] that do not block the start (the run is then disturbed)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.mode == "plan":
            return cmd_plan(args)
        if args.mode == "run":
            return cmd_run(args)
        return cmd_summarize(args)
    except Usage as problem:
        print(f"refused: {problem}", file=sys.stderr)
        return EXIT_USAGE
    except Invalid as problem:
        print(f"invalid: {problem}")
        return EXIT_INVALID
    except Exception:  # noqa: BLE001 - exit 5 is the internal-failure code
        traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
