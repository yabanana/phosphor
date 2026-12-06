#!/usr/bin/env python3
"""F16 ticket 32b: the backend of the particle-ordering keys of tools/f16_keys/32.py (`particles-pool-orbit`, `@still`, ...).

  python3 -I tools/f16_particle_order_check.py BINARY OUTDIR RIG

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_particle_order_check.sh while it holds the GPU lock, so this
file takes no lock.  It runs ONE renderer process of the rig (TWO for `rt` and `overflow`: the plain `orbit` command into OUTDIR/base
first, whose order lists the second run must reproduce byte for byte) and judges the `PARTICLES` lines of the log, the report fields of
ticket 03, the dump of `--debug-particles-dump` (`pool-<f>.bin`, `order-<f>.bin`) and, for `sort-off` and `default`, the graph (ticket 33b:
`default` -- no --particle-sort -- is sorted since owner decision E3; its graph must hold `Particle order`).

  RIG  orbit | still | overflow | apple9 | rt | async | transients | late | late-async | budget | sort-off | default

The built-in control is the ticket's `reference-front-to-back`: a Sorted check line must report `control M` with M > 0 whenever it has
more than one occupied slice K (the GPU list differs from the front-to-back reference), and a Sorted rig whose checks all have K <= 1
is an invalid run (the control would be void).  The `no-clear` local patch is the orchestrator's (rig `still`: its run must exit 1).

Exit status: 0 gate met, 1 gate failed, 2 usage (wrong arity, unknown rig, an extra argument), 3 invalid run (timeout, signal, a return
code or EXIT line that disagrees, fallback pipelines, no report, a malformed PARTICLES line, a forced Apple9 or overflow that is not
effective, a void control, a crash of this backend).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner
refuses exit 0 without it).
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from array import array

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
TIMEOUT_SECONDS = 140  # per renderer process: two of them (rt, overflow) stay below the runner's 300 s
USAGE = "usage: f16_particle_order_check.py BINARY OUTDIR RIG"

OVERFLOW_TOKENS = ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]
# scene / frames / warmup / interval: the fixture of the rig; tokens: replaced in place or appended; remove: options deleted with their
# values; graph: `--dump-graph OUTDIR/graph.dot` appended; mode: sorted | identity | none (the sort field of the check lines);
# expected: how the check frames are derived.
RIGS = {
    "orbit": {"scene": "particles-pool/orbit=1", "frames": 600, "warmup": 0, "interval": 60, "tokens": [], "remove": [],
              "graph": False, "mode": "sorted", "expected": "regular"},
    "still": {"scene": "particles-pool/orbit=1/pause=1", "frames": 630, "warmup": 0, "interval": 10, "tokens": [], "remove": [],
              "graph": False, "mode": "sorted", "expected": "regular"},
    "overflow": {"scene": "particles-pool/orbit=1", "frames": 600, "warmup": 0, "interval": 60, "tokens": OVERFLOW_TOKENS,
                 "remove": [], "graph": False, "mode": "sorted", "expected": "regular"},
    "apple9": {"scene": "particles-pool/orbit=1", "frames": 600, "warmup": 0, "interval": 60,
               "tokens": ["--force-family", "apple9"], "remove": [], "graph": False, "mode": "sorted", "expected": "regular"},
    "rt": {"scene": "particles-pool/orbit=1", "frames": 600, "warmup": 0, "interval": 60, "tokens": ["--rt", "on"], "remove": [],
           "graph": False, "mode": "sorted", "expected": "regular"},
    "async": {"scene": "particles-pool/orbit=1", "frames": 600, "warmup": 0, "interval": 60,
              "tokens": ["--debug-async-compute"], "remove": [], "graph": False, "mode": "sorted", "expected": "regular"},
    "transients": {"scene": "particles-pool/orbit=1", "frames": 600, "warmup": 0, "interval": 60,
                   "tokens": ["--debug-graph-transients"], "remove": [], "graph": False, "mode": "sorted", "expected": "regular"},
    "late": {"scene": "particles-pool-late", "frames": 472, "warmup": 128, "interval": 1, "tokens": [], "remove": [],
             "graph": False, "mode": "sorted", "expected": "from-first-step"},
    "late-async": {"scene": "particles-pool-late", "frames": 472, "warmup": 128, "interval": 60, "tokens": [],
                   "remove": ["--pipeline-sync"], "graph": False, "mode": "sorted", "expected": "from-first-step"},
    "budget": {"scene": "particles-budget", "frames": 384, "warmup": 128, "interval": 300,
               "tokens": ["--resolution", "1920x1080", "--particle-capacity", "65536"], "remove": [], "graph": False,
               "mode": "sorted", "expected": "regular"},
    "sort-off": {"scene": "particles-pool", "frames": 600, "warmup": 0, "interval": 600, "tokens": ["--particle-sort", "off"],
                 "remove": [], "graph": True, "mode": "identity", "expected": "regular"},
    "default": {"scene": "particles-pool", "frames": 600, "warmup": 0, "interval": 600, "tokens": [],
                "remove": ["--particle-sort"], "graph": True, "mode": "sorted", "expected": "regular"},  # ticket 33b: sorted by default (E3)
}
BASE_RIGS = ("rt", "overflow")  # their second run must reproduce the plain orbit run's order lists
BASE_RIG = "orbit"
STILL_WINDOW = (409, 419, 429)  # the three checks of the paused window of `particles-pool/orbit=1/pause=1`
SLICES = 1024
POOL_RECORD_BYTES = 48

CHECK_HEAD = re.compile(r"^PARTICLES frame (\d+) step (\d+)$")
SUMMARY_LINE = re.compile(r"^PARTICLES checks (\d+) \| failures (\d+) \| (PASS|FAIL)$")
FIELD = re.compile(r"^([a-z]+) (ok|FAIL)\b")
SORT = re.compile(r"^sort (ok|FAIL) \((?:(\d+) of (\d+), first (\d+))?(?:; )?(?:bounds gpu (\d+) (\d+) cpu (\d+) (\d+))?(?:; )?"
                  r"(?:slices (\d+), control (\d+)|identity)\)$")
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
REQUIRED_FIELDS = ("count", "order", "drops", "state")


def fixture(binary, outdir, rig):
    """The command of the ticket, in its order (the rig tokens replace an option in place or are appended)."""
    spec = RIGS[rig]
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", spec["scene"], "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
            "--frames", str(spec["frames"]), "--warmup", str(spec["warmup"]), "--fixed-timestep", "--no-ui", "--no-vsync",
            "--no-gpu-timing", "--pipeline-sync", "--transparency", "on", "--particle-capacity", "4096", "--particle-sort", "on",
            "--debug-particles", str(spec["interval"]), "--debug-particles-dump", str(pathlib.Path(outdir) / "dump")]


def remove_option(command, option):
    """`command` without `option` and its values (the tokens up to the next option)."""
    command = list(command)
    if option in command:
        start = command.index(option)
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        del command[start:end]
    return command


def build_command(binary, outdir, rig):
    spec = RIGS[rig]
    command = f16_check.replace_options(fixture(binary, outdir, rig), spec["tokens"])
    for option in spec["remove"]:
        command = remove_option(command, option)
    if spec["graph"]:
        command += ["--dump-graph", str(pathlib.Path(outdir) / "graph.dot")]
    return command + ["--report", str(pathlib.Path(outdir) / "report.json")]


# --- the log -----------------------------------------------------------------------------------------------------------------------

def parse_check(line):
    """A check line as {frame, fields, sort, verdict}, or None when malformed.  Every middle part is `<name> ok|FAIL`, the four fields
    of ticket 31b are present, and a `sort` part has one of the forms of ticket 32 (sort: state, K, M, identity)."""
    parts = line.split(" | ")
    head = CHECK_HEAD.match(parts[0]) if len(parts) >= 3 else None
    verdict = parts[-1].strip()
    if head is None or verdict not in ("PASS", "FAIL"):
        return None
    fields, sort = {}, None
    for part in parts[1:-1]:
        part = part.strip()
        if part.startswith("sort "):
            match = SORT.match(part)
            if match is None or sort is not None:
                return None
            identity = match.group(9) is None
            sort = {"state": match.group(1), "identity": identity,
                    "k": None if identity else int(match.group(9)), "m": None if identity else int(match.group(10))}
            fields["sort"] = match.group(1)
            continue
        match = FIELD.match(part)
        if match is None:
            return None
        fields[match.group(1)] = match.group(2)
    if any(name not in fields for name in REQUIRED_FIELDS):
        return None
    return {"frame": int(head.group(1)), "fields": fields, "sort": sort, "verdict": verdict}


def parse_particles(text):
    """(check lines, summary lines as (checks, failures, verdict), malformed lines): every line that starts with PARTICLES is one of them."""
    checks, summaries, malformed = [], [], []
    for line in text.splitlines():
        if not line.startswith("PARTICLES"):
            continue
        line = line.rstrip()
        summary = SUMMARY_LINE.match(line)
        if summary:
            summaries.append((int(summary.group(1)), int(summary.group(2)), summary.group(3)))
            continue
        check = parse_check(line)
        if check is None:
            malformed.append(line)
        else:
            checks.append(check)
    return checks, summaries, malformed


def field_failed(check):
    return check["verdict"] == "FAIL" or any(value == "FAIL" for value in check["fields"].values())


def sort_field_of(check):
    sort = check["sort"]
    if sort is None:
        return None
    return "identity" if sort["identity"] else [sort["k"], sort["m"]]


def read_report_file(outdir):
    try:
        return f16_check.read_report(outdir)
    except (OSError, ValueError):
        return None


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


# --- the verdicts ------------------------------------------------------------------------------------------------------------------

def invalid_reason(rig, forced_overflow, returncode, text, report, parsed, command=()):
    """Why the run is NOT a valid run of the rig (None when valid): the rules that make a verdict meaningless, before any gate."""
    checks, summaries, malformed = parsed
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if returncode is None:
        return f"the renderer timed out after {TIMEOUT_SECONDS} s"
    if returncode < 0 or returncode > 1:
        return f"return code {returncode}"
    if not exit_lines or int(exit_lines[-1]) != returncode:
        return f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}"
    draws = f16_check.process_fallback_draws(text, report, command)  # closure attempt 7 (WP EXCL): the captured frames' window
    if draws is None or draws > 0:
        return f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines"
    if report is None:
        return "no readable report.json"
    if malformed:
        return f"malformed PARTICLES line: {malformed[0][:120]}"
    if rig == "apple9":
        effective = str(((report.get("hardware") or {}).get("effective_capabilities", ""))).lower()
        if "apple9" not in effective:
            return "hardware.effective_capabilities is not apple9"
    verdict_fail = any(check["verdict"] == "FAIL" for check in checks)
    if forced_overflow:  # a valid forced overflow exits 1 from the meshlet check while every PARTICLES line passes
        without = "\n".join(line for line in text.splitlines() if not line.startswith("PARTICLES"))
        spec = RIGS[rig]
        problems = f16_check.overflow_problems(returncode, without, report, spec["frames"] + spec["warmup"])
        if problems:
            return "forced overflow: " + "; ".join(problems)
    elif returncode == 1 and not verdict_fail:
        return "exit 1 without a PARTICLES ... | FAIL line"
    if returncode == 0 and (verdict_fail or any(failures > 0 or verdict == "FAIL" for _, failures, verdict in summaries)):
        return "exit 0 although a PARTICLES line reports FAIL"
    if RIGS[rig]["mode"] == "sorted":
        ks = [check["sort"]["k"] for check in checks if check["sort"] is not None and not check["sort"]["identity"]]
        if checks and ks and all(k <= 1 for k in ks):
            return "every check has at most one occupied slice (K <= 1): the front-to-back control would be void"
    return None


def expected_frames(rig, report):
    """The check frames of the rig, or None when they cannot be derived (a late rig without `particles.first_step_frame`)."""
    spec = RIGS[rig]
    total = spec["frames"] + spec["warmup"]
    interval = spec["interval"]
    if spec["expected"] == "from-first-step":
        first = ((report.get("particles") or {}).get("first_step_frame"))
        if isinstance(first, bool) or not isinstance(first, int) or first < 0:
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


def gate_reasons(rig, outdir, parsed, report, base_outdir):
    """(reasons, orders compared): the gate G1..G9 of brief 32b on a valid run; no reason = met."""
    spec = RIGS[rig]
    checks, summaries, _ = parsed
    particles = report.get("particles") or {}
    dump = pathlib.Path(outdir) / "dump"
    frames = [check["frame"] for check in checks]
    reasons, compared = [], []
    expected = expected_frames(rig, report)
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
    if base_outdir is not None:
        differing = []
        for frame in frames:
            name = f"order-{frame}.bin"
            compared.append(name)
            if not same_bytes(dump / name, pathlib.Path(base_outdir) / "dump" / name):
                differing.append(frame)
        if differing:
            reasons.append(f"order lists differ from the base run (or are missing) on the frames {brief(differing)}")
    if spec["graph"]:
        graph = pathlib.Path(outdir) / "graph.dot"
        text = graph.read_text(errors="replace") if graph.is_file() else None
        if text is None:
            reasons.append("graph.dot is missing")
        elif not graph_has_pass(text, "Particle step") or graph_has_pass(text, "Particle order") != (mode == "sorted"):  # ticket 33b
            reasons.append("graph.dot must contain `Particle step` and " + ("`Particle order`" if mode == "sorted" else "not `Particle order`"))
    if rig == "budget" and report.get("gpu_allocations") != 0:
        reasons.append(f"gpu_allocations is {report.get('gpu_allocations')!r}, expected 0")
    if rig == "late-async":
        deferred = particles.get("deferred_frames_total")
        if isinstance(deferred, bool) or not isinstance(deferred, int) or deferred < 1:
            reasons.append(f"particles.deferred_frames_total is {deferred!r}, expected at least 1")
    return reasons, compared


# --- the run -----------------------------------------------------------------------------------------------------------------------

def parse_arguments(argv):
    """(binary, outdir, rig) or an error text."""
    arguments = list(argv)
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in RIGS:
        return f"unknown rig {rig!r} (one of {', '.join(RIGS)})"
    return binary, outdir, rig


def run_renderer(command, folder):
    """One renderer process: (return code or None on a timeout, log text, report or None, parsed PARTICLES lines)."""
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS, check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    text = log.read_text(errors="replace")
    return returncode, text, read_report_file(folder), parse_particles(text)


def finish(outdir, rig, verdict, returncode, parsed, orders, reason):
    checks, summaries, _ = parsed
    n = len(checks)
    write_summary(outdir, {
        "rig": rig,
        "exit": verdict,
        "returncode": returncode,
        "check_frames": [check["frame"] for check in checks],
        "sort_fields": [sort_field_of(check) for check in checks],
        "failed_fields": sorted({name for check in checks for name, value in check["fields"].items() if value == "FAIL"}),
        "summary_line": summaries == [(n, 0, "PASS")],
        "orders_compared": orders,
        "reason": reason,
    })
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"particle-order rig {rig}: {name}" + (f": {reason}" if reason else ""))
    return verdict


def run(binary, outdir, rig):
    """The renderer process(es) of the rig and the verdict; any exception is turned into an invalid run by main."""
    outdir.mkdir(parents=True, exist_ok=True)
    base_outdir = None
    if rig in BASE_RIGS:
        base_outdir = outdir / "base"
        base_command = build_command(binary, base_outdir, BASE_RIG)
        returncode, text, report, parsed = run_renderer(base_command, base_outdir)
        reason = invalid_reason(BASE_RIG, False, returncode, text, report, parsed, base_command)
        if reason:
            return finish(outdir, rig, EXIT_INVALID, returncode, ([], [], []), [], f"base run (the plain {BASE_RIG} command): {reason}")
    command = build_command(binary, outdir, rig)
    returncode, text, report, parsed = run_renderer(command, outdir)
    reason = invalid_reason(rig, rig == "overflow", returncode, text, report, parsed, command)
    if reason:
        return finish(outdir, rig, EXIT_INVALID, returncode, parsed, [], reason)
    reasons, compared = gate_reasons(rig, outdir, parsed, report, base_outdir)
    return finish(outdir, rig, EXIT_FAILED if reasons else EXIT_MET, returncode, parsed, compared, "; ".join(reasons))


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig = parsed
    try:
        return run(binary, pathlib.Path(outdir), rig)
    except Exception as error:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        message = f"particle-order rig {rig}: backend crashed: {type(error).__name__}: {error}"
        try:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            write_summary(outdir, {"rig": rig, "exit": EXIT_INVALID, "returncode": None, "check_frames": [], "sort_fields": [],
                                   "failed_fields": [], "summary_line": False, "orders_compared": [],
                                   "reason": f"{type(error).__name__}: {error}"})
        except Exception as write_error:  # the exit status still says invalid; the runner then refuses the missing summary too
            message += f"; cannot write summary.json: {type(write_error).__name__}: {write_error}"
        print(" ".join(message.split()), file=sys.stderr)
        return EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
