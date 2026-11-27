#!/usr/bin/env python3
"""F16 ticket 22 (brief 22b): the backend of the absence keys of tools/f16_keys/22.py.

  python3 -I tools/f16_absence.py BINARY OUTDIR RIG [--control NAME]        (through tools/f16_absence.sh)
  python3 -I tools/f16_absence.py --f13-f14 NEW_DIR BASE_DIR OUTDIR         (CPU only)

Absence = a scene without blended draws neither lists the transparency passes nor costs anything: the new binary against the base binary
(`F16_BASE_BINARY`, default <repo>/build/f16-base/phosphor) on the same command (pass nodes of the graph dump, `transparency.pass_present`,
`pipelines.requests`), against `--transparency off` (every `memory.categories` entry), and the two special rigs.  Stdlib only; the renderer
processes run one after the other and the call is bounded by BUDGET_SECONDS (an exhausted budget is an invalid run).
  structural          the `sponza-d2-short` case and the `sponza-d2` case of tools/f16_exact.sh, on both binaries          [4 runs]
  structural-exact    the other four tools/f16_exact.sh cases, both binaries                                              [8]
  structural-f15-sun  base-grid-sun and specular-grid-sun (tools/f15_check.py capture_command), both binaries              [4]
  structural-f15-rt   specular-grid-env@rt and transmission-thin-volume, both binaries                                     [4]
  allocation          sponza-d2-short and base-grid-sun with and without `--transparency off`: equal categories             [4]
  backdrop            the oit-backdrop rig with and without `--transparency off` (new binary): no pass, equal PNGs         [2]
  tiny-quad-memory    tiny-quad and tiny-quad/bg=1: both passes present, then absent; the bytes_max delta <= 20 MiB         [2]
Controls (each must FAIL the gate, exit 1): always-present on `structural` (the pass wanted without content, the identity composite:
the PFMs must stay byte-equal, else invalid) and on `allocation`.
`--f13-f14` reads the renderer.json of the five cases of the F13 / F14 subset run (tools/f13_f14_check.py) against 01b's baseline.

Every run appends `--report OUTDIR/<stem>.json --dump-graph OUTDIR/<stem>.dot` (replacing a value already present).  A run is VALID only when it
ended by itself with return code 0 and `EXIT 0` as its last non-blank line (22b item 3).
Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of
summary.json included).  OUTDIR/summary.json is written for 0, 1 and 3: {"rig", "control", "verdict", "reasons", "runs", "published"}.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_png as png  # noqa: E402

REPO = HERE.parent
EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
USAGE = ("usage: f16_absence.py BINARY OUTDIR RIG [--control NAME]\n"
         "       f16_absence.py --f13-f14 NEW_DIR BASE_DIR OUTDIR")
BUDGET_SECONDS = 270  # below the runner's 300 s (tools/f16_decal_check.py:58-59)
RUN_TIMEOUT_SECONDS = 120
TINY_QUAD_MEMORY_BYTES = 20 * 1024 * 1024  # decision 13, the `tiny-quad` row (not an id of tools/f16_thresholds.json)
CAPTURE_FRAME = "127"  # FRAMES - 1 of tools/f15_check.py (FRAMES = 128), the frame capture_command captures
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
# src/rendergraph/graph_dump.cpp:255-281: a pass node is `p<N> [shape=box, label="<pass name>\n<type>, ...`; the names are
# src/renderer/f16_names.h:29-30.  The `\n` of the dump is the two characters backslash and n.
PASS_LABEL = re.compile(r'label="Transparency\\n')
COMPOSITE_LABEL = re.compile(r'label="Transparency composite\\n')
PASS_NODE = re.compile(r"\[shape=box")
F13_F14_CASES = ("mirror-ssr", "probe-box-t0", "fog-homogeneous-oracle", "fog-slicing", "atmo-night")
EXACT_CASES = ("sponza-d2", "cornell-restir", "cornell-clustered-ssr", "manylights-restir", "grid-sky")
CAPTURE_OPTIONS = ("--capture-linear", "--capture-linear-frame", "--capture-linear-signal", "--capture-linear-accumulate",
                   "--export-reference", "--export-reference-frame")
RIGS = {
    "structural": ["sponza-d2-short", "sponza-d2"],
    "structural-exact": ["cornell-restir", "cornell-clustered-ssr", "manylights-restir", "grid-sky"],
    "structural-f15-sun": ["base-grid-sun", "specular-grid-sun"],
    "structural-f15-rt": ["specular-grid-env@rt", "transmission-thin-volume"],
}
HANDLERS = {**{rig: "judge_structural" for rig in RIGS}, "allocation": "judge_allocation", "backdrop": "judge_backdrop",
            "tiny-quad-memory": "judge_tiny_quad"}
CONTROLS = {"structural": ("always-present",), "allocation": ("always-present",)}
BACKDROP_TOKENS = ["--scene", "procedural", "--bench", "2", "--material-scenario", "oit-backdrop", "--render-path", "visibility", "--geometry-path",
                   "mesh", "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync",
                   "--pipeline-sync"]
TINY_QUAD_TOKENS = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--resolution", "1920x1080",
                    "--fixed-timestep", "--lighting-seed", "1"]


class InvalidRun(Exception):
    """An invalid run (verdict 3): the reason goes into the summary."""


class Context:
    def __init__(self, binary, outdir, state):
        self.binary = str(binary)
        self.out = pathlib.Path(outdir)
        self.state = state
        self.deadline = time.monotonic() + BUDGET_SECONDS


# --- inputs -----------------------------------------------------------------------------------------------------------------------
def load_module(name):
    """tools/<name>.py imported by path (module level: stdlib and tools/ siblings, no lock taken on import)."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def base_binary():
    path = pathlib.Path(os.environ.get("F16_BASE_BINARY") or REPO / "build" / "f16-base" / "phosphor")
    if not path.is_file():
        raise InvalidRun(f"the base binary {path} is missing (F16_BASE_BINARY)")
    return str(path)


def sponza_path():
    """F16_SPONZA, else the main checkout's assets/sponza/Sponza.gltf (the first entry of `git worktree list --porcelain`, as f16_exact.sh)."""
    explicit = os.environ.get("F16_SPONZA")
    if explicit:
        path = pathlib.Path(explicit)
    else:
        listing = subprocess.run(["git", "-C", str(REPO), "worktree", "list", "--porcelain"], capture_output=True, text=True, timeout=30,
                                 check=False).stdout
        first = next((line[len("worktree "):] for line in listing.splitlines() if line.startswith("worktree ")), "")
        path = pathlib.Path(first) / "assets" / "sponza" / "Sponza.gltf"
    if not path.is_file():
        raise InvalidRun(f"the Sponza scene {path} is missing (F16_SPONZA)")
    return str(path)


def exact_tokens(name):
    """The CASE text and COMMON of tools/f16_exact.sh:33-41 for one case, `$SPONZA` expanded."""
    text = (HERE / "f16_exact.sh").read_text()
    common = re.search(r"^COMMON=\((.*)\)$", text, re.M)
    case = re.search(rf'^CASE\[{re.escape(name)}\]="(.*)"$', text, re.M)
    if common is None or case is None:
        raise InvalidRun(f"tools/f16_exact.sh has no case {name}")
    return case.group(1).replace("$SPONZA", sponza_path()).split() + common.group(1).split()


def remove_options(argv, names):
    """`argv` without the options of `names`, each with its values (values never start with `--`)."""
    result, index = [argv[0]], 1
    while index < len(argv):
        if argv[index] in names:
            index += 1
            while index < len(argv) and not argv[index].startswith("--"):
                index += 1
        else:
            result.append(argv[index])
            index += 1
    return result


def with_options(argv, tokens):
    import f16_check
    return f16_check.replace_options(argv, list(tokens))


def case_command(ctx, binary, name):
    """The command of one case on `binary`, before `--report` / `--dump-graph` are appended."""
    if name == "sponza-d2-short":
        band = load_module("f16_band")
        tokens = [sponza_path() if token == band.SPONZA_TOKEN else token for token in band.D2_SCENE_ARGS]
        return with_options([binary, *tokens], ["--frames", "8", "--warmup", "0"])
    if name in EXACT_CASES:
        return [binary, *exact_tokens(name)]
    # The four F15 commands: capture_command(binary, name, folder) with at most four positional arguments (never engine_args), its capture
    # options removed (the absence rigs judge reports and dumps); the report option is replaced by the caller.
    f15 = load_module("f15_check")
    folder = ctx.out / "f15" / name.replace("@", "_")
    argv = f15.capture_command(binary, name, folder)
    return remove_options(argv, CAPTURE_OPTIONS)


# --- one renderer process ---------------------------------------------------------------------------------------------------------
def environment():
    return {key: value for key, value in os.environ.items() if key not in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")}


def read_json(path):
    try:
        document = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError) as error:
        raise InvalidRun(f"{path}: unreadable ({type(error).__name__})") from None
    if not isinstance(document, dict):
        raise InvalidRun(f"{path}: not a JSON object")
    return document


def required(document, *keys, where="report"):
    value = document
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise InvalidRun(f"{where}: missing {'.'.join(keys)}")
        value = value[key]
    return value


def run_command(ctx, stem, argv):
    """Runs one renderer with the report and the dump of `stem`; returns {"report", "dot", "text"} of a VALID run (else InvalidRun)."""
    ctx.out.mkdir(parents=True, exist_ok=True)
    report, dot, log = ctx.out / f"{stem}.json", ctx.out / f"{stem}.dot", ctx.out / f"{stem}.log"
    for stale in (report, dot):
        stale.unlink(missing_ok=True)
    argv = with_options(argv, ["--report", str(report), "--dump-graph", str(dot)])
    left = ctx.deadline - time.monotonic()
    if left <= 0:
        raise InvalidRun(f"{stem}: the {BUDGET_SECONDS} s budget of the call is exhausted")
    timeout = min(RUN_TIMEOUT_SECONDS, left)
    record = {"name": stem, "argv": argv, "returncode": None, "seconds": None, "log": str(log)}
    ctx.state["runs"].append(record)
    begun = time.monotonic()
    with log.open("wb") as output:
        try:
            record["returncode"] = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, env=environment(),
                                                  check=False).returncode
        except subprocess.TimeoutExpired:
            raise InvalidRun(f"{stem}: the renderer timed out after {timeout:.0f} s") from None
    record["seconds"] = round(time.monotonic() - begun, 2)
    code = record["returncode"]
    text = log.read_text(errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    match = EXIT_LINE.fullmatch(lines[-1]) if lines else None
    if code < 0:
        raise InvalidRun(f"{stem}: the renderer died with signal {-code}")
    if match is None or int(match.group(1)) != code:
        raise InvalidRun(f"{stem}: the last log line is not the EXIT line of return code {code}")
    if code != 0:
        raise InvalidRun(f"{stem}: return code {code}, expected 0")
    dot_text = dot.read_text(errors="replace") if dot.is_file() else None
    if dot_text is None or not PASS_NODE.search(dot_text):
        raise InvalidRun(f"{stem}: no readable graph dump with a pass node")
    return {"report": read_json(report), "dot": dot_text, "text": text}


def pass_listing(dot_text):
    return {"transparency": bool(PASS_LABEL.search(dot_text)), "composite": bool(COMPOSITE_LABEL.search(dot_text))}


def pass_present(report):
    value = required(report, "transparency", "pass_present")
    if not isinstance(value, bool):
        raise InvalidRun("report: transparency.pass_present is not a boolean")
    return value


def requests_of(report):
    return required(report, "pipelines", "requests")


def categories_of(report):
    """{category: (count_last, bytes_max)} of `memory.categories` (src/diagnostics/bench_report.cpp:264-269)."""
    raw = required(report, "memory", "categories")
    if not isinstance(raw, dict):
        raise InvalidRun("report: memory.categories is not an object")
    return {name: (required(entry, "count_last", where=name), required(entry, "bytes_max", where=name)) for name, entry in raw.items()}


def category_differences(first, second):
    reasons = []
    for name in sorted(set(first) | set(second)):
        if first.get(name) != second.get(name):
            reasons.append(f"category {name}: (count_last, bytes_max) {first.get(name)} against {second.get(name)}")
    return reasons


# --- structural and the always-present control --------------------------------------------------------------------------------
def judge_structural(ctx, rig, control):
    if control == "always-present":
        return structural_control(ctx)
    new_binary, base = ctx.binary, base_binary()
    reasons = []
    cases = ctx.state["published"].setdefault("cases", {})
    for name in RIGS[rig]:
        stem = name
        new = run_command(ctx, f"{stem}-new", case_command(ctx, new_binary, name))
        old = run_command(ctx, f"{stem}-base", case_command(ctx, base, name))
        listing, present = pass_listing(new["dot"]), pass_present(new["report"])
        new_requests, base_requests = requests_of(new["report"]), requests_of(old["report"])
        cases[name] = {"passes_listed": listing, "pass_present": present, "requests_new": new_requests, "requests_base": base_requests}
        if listing["transparency"] or listing["composite"]:
            reasons.append(f"{name}: the new dump lists a Transparency pass node")
        if present:
            reasons.append(f"{name}: transparency.pass_present is true")
        if new_requests != base_requests:
            reasons.append(f"{name}: pipelines.requests {new_requests} (new) against {base_requests} (base)")
    return reasons


def structural_control(ctx):
    """always-present on the base-grid-sun command (22's frozen line 11): fails the gate when the control lists both passes, reports the pass
    present and requests more pipelines than the plain run; VALID only when both runs are valid and the two PFMs are byte-equal (22's R10)."""
    runs = {}
    for stem, extra in (("control", ["--debug-transparency-corrupt", "always-present"]), ("plain", [])):
        pfm = ctx.out / f"{stem}.pfm"
        pfm.unlink(missing_ok=True)
        # Appended as a plain list: replace_options inserts a NEW option before an existing --capture-linear.
        argv = with_options(case_command(ctx, ctx.binary, "base-grid-sun"), extra) + [
            "--capture-linear", str(pfm), "--capture-linear-frame", CAPTURE_FRAME, "--capture-linear-signal", "hdr"]
        runs[stem] = run_command(ctx, stem, argv)
        runs[stem]["pfm"] = pfm
    for stem in runs:
        if not runs[stem]["pfm"].is_file():
            raise InvalidRun(f"{stem}: the capture {runs[stem]['pfm']} is missing")
    if runs["control"]["pfm"].read_bytes() != runs["plain"]["pfm"].read_bytes():
        raise InvalidRun("the control's PFM differs from the plain run's (the identity composite is broken)")
    listing = pass_listing(runs["control"]["dot"])
    present = pass_present(runs["control"]["report"])
    difference = requests_of(runs["control"]["report"]) - requests_of(runs["plain"]["report"])
    ctx.state["published"].update({"passes_listed": listing, "pass_present": present, "requests_difference": difference})
    if listing["transparency"] and listing["composite"] and present and difference != 0:
        return [f"the control lists both passes, pass_present is true and requests differ by {difference}"]
    return []


# --- allocation -----------------------------------------------------------------------------------------------------------------
def judge_allocation(ctx, rig, control):
    if control == "always-present":
        control_run = run_command(ctx, "control", with_options(case_command(ctx, ctx.binary, "base-grid-sun"),
                                                               ["--debug-transparency-corrupt", "always-present"]))
        off = run_command(ctx, "transparency-off", with_options(case_command(ctx, ctx.binary, "base-grid-sun"), ["--transparency", "off"]))
        reasons = category_differences(categories_of(control_run["report"]), categories_of(off["report"]))
        ctx.state["published"]["category_differences"] = reasons
        return reasons
    reasons = []
    for name in ("sponza-d2-short", "base-grid-sun"):
        on = run_command(ctx, f"{name}-on", case_command(ctx, ctx.binary, name))
        off = run_command(ctx, f"{name}-off", with_options(case_command(ctx, ctx.binary, name), ["--transparency", "off"]))
        differences = category_differences(categories_of(on["report"]), categories_of(off["report"]))
        ctx.state["published"].setdefault("cases", {})[name] = {"differences": differences}
        reasons += [f"{name}: {difference}" for difference in differences]
    return reasons


# --- backdrop and tiny-quad -----------------------------------------------------------------------------------------------------------
def judge_backdrop(ctx, rig, control):
    """Set (e), the new binary only: frozen line 9, with and without `--transparency off`."""
    signatures, reasons = {}, []
    for arm, extra in (("on", []), ("off", ["--transparency", "off"])):
        capture = ctx.out / f"{arm}.png"
        capture.unlink(missing_ok=True)
        argv = with_options([ctx.binary], [*BACKDROP_TOKENS, "--capture", str(capture), "--report", "x", "--dump-graph", "x"])
        run = run_command(ctx, f"backdrop-{arm}", with_options(argv, extra))
        if not capture.is_file():
            raise InvalidRun(f"backdrop {arm}: the capture {capture} is missing")
        listing = pass_listing(run["dot"])
        if listing["transparency"] or listing["composite"]:
            reasons.append(f"backdrop {arm}: the dump lists a Transparency pass node")
        signatures[arm] = png.png_signature(capture)
    ctx.state["published"]["pngs_equal"] = signatures["on"] == signatures["off"]
    if signatures["on"] != signatures["off"]:
        reasons.append("the backdrop PNGs differ with and without --transparency off")
    return reasons


def judge_tiny_quad(ctx, rig, control):
    """22's frozen line 10: tiny-quad against tiny-quad/bg=1 (decision 13: pass present, negligible coverage, <= 20 MiB)."""
    runs = {}
    for stem, scenario in (("tiny-quad", "tiny-quad"), ("tiny-quad-bg", "tiny-quad/bg=1")):
        argv = with_options([ctx.binary], [*TINY_QUAD_TOKENS, "--material-scenario", scenario, "--frames", "8", "--warmup", "0", "--pipeline-sync",
                                           "--no-ui", "--no-vsync"])
        runs[stem] = run_command(ctx, stem, argv)
    quad, background = runs["tiny-quad"], runs["tiny-quad-bg"]
    reasons = []
    quad_listing, background_listing = pass_listing(quad["dot"]), pass_listing(background["dot"])
    if not (quad_listing["transparency"] and quad_listing["composite"]):
        reasons.append("tiny-quad: the dump does not list both transparency passes")
    if background_listing["transparency"] or background_listing["composite"]:
        reasons.append("tiny-quad/bg=1: the dump lists a transparency pass")
    quad_categories, background_categories = categories_of(quad["report"]), categories_of(background["report"])
    delta = sum(quad_categories.get(name, (0, 0))[1] - background_categories.get(name, (0, 0))[1]
                for name in set(quad_categories) | set(background_categories))
    ctx.state["published"].update({"bytes_max_delta": delta, "limit_bytes": TINY_QUAD_MEMORY_BYTES, "passes_listed": quad_listing})
    if delta > TINY_QUAD_MEMORY_BYTES:
        reasons.append(f"the bytes_max delta {delta} exceeds {TINY_QUAD_MEMORY_BYTES}")
    return reasons


# --- the CPU-only F13 / F14 mode ---------------------------------------------------------------------------------------------------
def judge_f13_f14(new_dir, base_dir, state):
    reasons, cases = [], {}
    for name in F13_F14_CASES:
        new = read_json(pathlib.Path(new_dir) / name / "renderer.json")
        base = read_json(pathlib.Path(base_dir) / name / "renderer.json")
        present = pass_present(new)  # the base binary predates the object: only the new side is read
        new_requests, base_requests = requests_of(new), requests_of(base)
        cases[name] = {"pass_present": present, "requests_new": new_requests, "requests_base": base_requests}
        if present:
            reasons.append(f"{name}: transparency.pass_present is true")
        if new_requests != base_requests:
            reasons.append(f"{name}: pipelines.requests {new_requests} (new) against {base_requests} (base)")
    state["published"]["cases"] = cases
    return reasons


# --- command line -----------------------------------------------------------------------------------------------------------------
def parse_arguments(argv):
    arguments = list(argv)
    if arguments[:1] == ["--f13-f14"]:
        if len(arguments) != 4:
            return "--f13-f14 needs NEW_DIR BASE_DIR OUTDIR"
        return "f13-f14", arguments[1:]
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in HANDLERS:
        return f"unknown rig {rig!r} (one of {', '.join(HANDLERS)})"
    if control is not None and control not in CONTROLS.get(rig, ()):
        return f"unknown control {control!r} for the rig {rig}"
    return "rig", (binary, outdir, rig, control)


def write_summary(outdir, state):
    folder = pathlib.Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(state, indent=2) + "\n")


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    mode, arguments = parsed
    if mode == "f13-f14":
        new_dir, base_dir, outdir = arguments
        rig, control = "f13-f14", None
    else:
        binary, outdir, rig, control = arguments
    state = {"rig": rig, "control": control, "verdict": None, "reasons": [], "runs": [], "published": {}}
    try:
        if mode == "f13-f14":
            reasons = judge_f13_f14(new_dir, base_dir, state)
        else:
            pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
            reasons = globals()[HANDLERS[rig]](Context(binary, outdir, state), rig, control)
        verdict, state["reasons"] = (EXIT_FAILED if reasons else EXIT_MET), list(reasons)
    except InvalidRun as error:
        verdict, state["reasons"] = EXIT_INVALID, [str(error)]
    except Exception:  # a crash of the backend is an invalid run (3), never a failed gate (1)
        verdict, state["reasons"] = EXIT_INVALID, [traceback.format_exc().strip().splitlines()[-1]]
    state["verdict"] = verdict
    try:
        write_summary(outdir, state)
    except Exception as error:  # a verdict without its evidence is an invalid run
        print(f"absence: cannot write summary.json: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_INVALID
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"absence rig {rig}{' control ' + control if control else ''}: {name}" + (f": {'; '.join(state['reasons'])}" if state["reasons"] else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
