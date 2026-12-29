#!/usr/bin/env python3
"""F16 closure round (attempt 7): the direct `maxTotalThreadsPerThreadgroup` readout of the 1024-thread and collision kernels.

Until now the 1024-thread kernels of F16 (the transparent candidate and order kernels, the particle step / order kernels, the depth-collision
kernel) were only inferred to be admitted from passing image and count keys.  The engine already logs the pipeline reflection of every
compute pipeline it creates, `COMPUTE_LIMITS <label> fn=<function> maxThreads=<n> staticTG=<n> ...` (src/platform/metal/pipeline_cache.cpp
`noteComputeLimits`, enabled by the environment variable PHOSPHOR_LOG_COMPUTE_LIMITS).  This tool runs three short rigs with that variable set
and asserts, per kernel, that every logged pipeline of the function allows at least the threads per threadgroup its dispatch uses.

The group sizes are read from the product headers (PHOSPHOR_GPU_CONSTANT lines), not copied: a header change moves the requirement.

  f16_threadgroup_limits.py BINARY OUTDIR [--control no-collision|double-need]    run the three rigs and judge them (one GPU process at a time)
  f16_threadgroup_limits.py --evaluate PROFILE[,PROFILE...] LOG [LOG...] [--double-need]   judge existing logs (no GPU)

Exit 0 every required kernel logged, each pipeline at or above its group; 1 a kernel below its group or not logged; 2 usage; 3 invalid run
(a rig exited non-zero or timed out, or no COMPUTE_LIMITS line at all: the variable was not honoured).  OUTDIR/summary.json for 0, 1 and 3.
Controls (the run must exit 1): `no-collision` runs the particle rig on a scene without depth collision, so `particle_update_depth` is never
logged; `double-need` doubles every requirement, so a correct 1024 limit fails the comparison.
"""
import ast
import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
PROCESS_SECONDS = 120
ENV_VARIABLE = "PHOSPHOR_LOG_COMPUTE_LIMITS"
USAGE = ("usage: f16_threadgroup_limits.py BINARY OUTDIR [--control no-collision|double-need]\n"
         "       f16_threadgroup_limits.py --evaluate PROFILE[,PROFILE...] LOG [LOG...] [--double-need]")

HEADERS = ("src/renderer/gpu_types.h", "src/renderer/gpu_scene_layout.h", "src/renderer/meshlet_layout.h", "src/renderer/transparent_order_math.h",
           "src/renderer/particle_layout.h", "src/renderer/particle_light_layout.h", "src/renderer/decal_layout.h")
CONSTANT = re.compile(r"^\s*PHOSPHOR_GPU_CONSTANT\s+u32\s+(\w+)\s*=\s*([^;]+);", re.M)
LIMITS = re.compile(r"COMPUTE_LIMITS (?P<label>.*?) fn=(?P<fn>[A-Za-z0-9_:]+) maxThreads=(?P<max>\d+) staticTG=(?P<static>\d+)")

# profile -> [(function, group-size expression over the header constants)]; the expression is the number of threads one threadgroup of the
# dispatch holds (the guard of the dispatch site: kernelState / transparentKernelsReady refuse a pipeline below it).
PROFILES = {
    "oit": [("meshlet_tcand_count", "MESHLET_SCAN_GROUP"), ("meshlet_tcand_scan", "MESHLET_SCAN_GROUP"),
            ("meshlet_tcand_write", "MESHLET_SCAN_GROUP"), ("transparent_order_sort", "TRANSPARENT_ORDER_THREADS"),
            ("transparent_order_prefix", "TRANSPARENT_ORDER_THREADS"), ("transparent_order_write", "TRANSPARENT_ORDER_THREADS")],
    "particles": [("particle_update", "PARTICLE_STEP_GROUP"), ("particle_compact_scan", "PARTICLE_STEP_GROUP"),
                  ("particle_compact_write", "PARTICLE_STEP_GROUP"), ("particle_spawn", "PARTICLE_SPAWN_GROUP"),
                  ("particle_order_clear", "PARTICLE_STEP_GROUP"), ("particle_order_keys", "PARTICLE_STEP_GROUP"),
                  ("particle_order_count", "PARTICLE_STEP_GROUP"), ("particle_order_scan", "PARTICLE_STEP_GROUP"),
                  ("particle_order_write", "PARTICLE_STEP_GROUP")],
    "collision": [("particle_update_depth", "PARTICLE_STEP_GROUP")],
    "decals": [("decal_rects", "DECAL_RECTS_GROUP"), ("decal_tile_mask", "DECAL_MASK_GROUP_X * DECAL_MASK_GROUP_Y")],
    # the "Decal rows" pass exists only while a frame's uploaded rows have an attached row (decal-attached), never on decal-mask-64
    "decal_rows": [("decal_rows_resolve", "DECAL_ROWS_GROUP")],
}
# The rigs of a run: name -> profiles its log must satisfy.
RUN_PROFILES = {"oit": ("oit",), "particles": ("particles", "collision"), "decals": ("decals",), "decal-rows": ("decal_rows",)}


class InvalidRun(Exception):
    """A run that is not evidence: exit 3."""


def read_constants(root=ROOT):
    """{name: int} of every PHOSPHOR_GPU_CONSTANT u32 of the layout headers (expressions over earlier constants, shifts and products)."""
    values = {}
    for header in HEADERS:
        text = (pathlib.Path(root) / header).read_text()
        for name, expression in CONSTANT.findall(text):
            try:
                values[name] = evaluate(expression, values)
            except ValueError:
                continue  # an expression over something that is not a plain constant: not one of ours
    return values


def evaluate(expression, values):
    """An integer expression of numbers, known names and + - * << >> | (no calls, no attributes)."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            operations = {ast.Add: lambda: left + right, ast.Sub: lambda: left - right, ast.Mult: lambda: left * right,
                          ast.LShift: lambda: left << right, ast.RShift: lambda: left >> right, ast.BitOr: lambda: left | right,
                          ast.FloorDiv: lambda: left // right}
            if type(node.op) in operations:
                return operations[type(node.op)]()
        raise ValueError(f"unsupported expression {expression!r}")
    cleaned = re.sub(r"\b(0[xX][0-9A-Fa-f]+|\d+)[uU]\b", r"\1", expression.strip())
    try:
        return walk(ast.parse(cleaned, mode="eval"))
    except SyntaxError as error:
        raise ValueError(f"unsupported expression {expression!r}") from error


def requirements(profiles, constants, double=False):
    """{function: needed threads} of the named profiles."""
    needed = {}
    for profile in profiles:
        for function, expression in PROFILES[profile]:
            need = evaluate(expression, constants)
            needed[function] = need * 2 if double else need
    return needed


def parse_limits(text):
    """[(function, maxThreads)] of the COMPUTE_LIMITS lines of a log; InvalidRun for a malformed line (the prefix without its fields)."""
    seen = []
    for line in text.splitlines():
        if "COMPUTE_LIMITS" not in line:
            continue
        match = LIMITS.search(line)
        if match is None:
            raise InvalidRun(f"malformed COMPUTE_LIMITS line: {line.strip()[:160]}")
        seen.append((match.group("fn").rsplit("::", 1)[-1], int(match.group("max"))))  # an exact-math variant is `phx_exact::<function>`
    return seen


def judge(texts, profiles, constants, double=False):
    """(rows, problems): rows are {fn, need, lines, min_max, verdict}; a problem is a human-readable reason (a kernel below its group, or
    never logged).  InvalidRun when no log has any COMPUTE_LIMITS line."""
    need = requirements(profiles, constants, double)
    observed = {}
    total = 0
    for text in texts:
        for function, maximum in parse_limits(text):
            total += 1
            observed.setdefault(function, []).append(maximum)
    if total == 0:
        raise InvalidRun(f"no COMPUTE_LIMITS line in the logs: {ENV_VARIABLE} was not honoured, or no compute pipeline was created")
    rows, problems = [], []
    for function in sorted(need):
        values = observed.get(function, [])
        row = {"fn": function, "need": need[function], "lines": len(values), "min_max": min(values) if values else None}
        if not values:
            row["verdict"] = "NOT LOGGED"
            problems.append(f"{function}: no COMPUTE_LIMITS line (the kernel was never created by the rig)")
        elif min(values) < need[function]:
            row["verdict"] = "FAIL"
            problems.append(f"{function}: maxThreads {min(values)} < {need[function]} threads per threadgroup")
        else:
            row["verdict"] = "ok"
        rows.append(row)
    return rows, problems


# --- the rigs ---------------------------------------------------------------------------------------------------------------------------

def oit_command(binary):
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", "oit-quads", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
            "--debug-meshlets", "1"]


def particle_command(binary, scene):
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "24",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
            "--particle-capacity", "4096", "--particle-sort", "on"]


def decal_command(binary, scene="decal-mask-64"):
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--resolution", "1280x720", "--warmup", "8", "--frames", "8", "--fixed-timestep",
            "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-decals", "1"]


def commands(binary, control=None):
    """{run: argv}.  The `no-collision` control swaps the bounce scene (depth collision) for the plain pool scene, which has none."""
    scene = "particles-pool" if control == "no-collision" else "particles-bounce"
    return {"oit": oit_command(binary), "particles": particle_command(binary, scene), "decals": decal_command(binary),
            "decal-rows": decal_command(binary, "decal-attached")}


def launch(argv, log_path, environment):
    """The text of one renderer run (stdout and stderr), written to log_path; InvalidRun on a non-zero exit or a timeout."""
    try:
        with gpu_lock.hold():
            done = subprocess.run(argv, capture_output=True, text=True, timeout=PROCESS_SECONDS, check=False, env=environment)
    except subprocess.TimeoutExpired:
        raise InvalidRun(f"{pathlib.Path(argv[0]).name} timed out after {PROCESS_SECONDS} s") from None
    except OSError as error:
        raise InvalidRun(f"cannot start {argv[0]}: {error}") from error
    text = done.stdout + done.stderr
    log_path.write_text(text)
    if done.returncode != 0:
        raise InvalidRun(f"{log_path.name}: the renderer exited with {done.returncode}")
    return text


def run_rigs(binary, outdir, control, environment, constants):
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    environment = dict(environment, **{ENV_VARIABLE: "1"})
    summary = {"control": control, "runs": {}, "rows": [], "problems": []}
    rows, problems = [], []
    for name, argv in commands(binary, control).items():
        text = launch(argv, out / f"{name}.log", environment)
        run_rows, run_problems = judge([text], RUN_PROFILES[name], constants, double=control == "double-need")
        rows += [dict(row, run=name) for row in run_rows]
        problems += [f"{name}: {problem}" for problem in run_problems]
        summary["runs"][name] = {"argv": argv, "log": f"{name}.log", "pipelines_logged": len(parse_limits(text))}
    summary["rows"], summary["problems"] = rows, problems
    return summary


def format_table(rows):
    lines = [f"{'run':<10} {'kernel':<26} {'need':>5} {'lines':>5} {'min maxThreads':>14}  verdict"]
    for row in rows:
        lines.append(f"{row.get('run', '-'):<10} {row['fn']:<26} {row['need']:>5} {row['lines']:>5} "
                     f"{'-' if row['min_max'] is None else row['min_max']:>14}  {row['verdict']}")
    return "\n".join(lines)


# --- the command line -------------------------------------------------------------------------------------------------------------------

def evaluate_logs(arguments):
    double = "--double-need" in arguments
    arguments = [a for a in arguments if a != "--double-need"]
    if len(arguments) < 2:
        return EXIT_USAGE, USAGE
    profiles = arguments[0].split(",")
    unknown = [p for p in profiles if p not in PROFILES]
    if unknown:
        return EXIT_USAGE, f"unknown profile {unknown[0]!r} (one of {', '.join(PROFILES)})"
    texts = []
    for path in arguments[1:]:
        if not pathlib.Path(path).is_file():
            return EXIT_USAGE, f"LOG {path!r} is not a file"
        texts.append(pathlib.Path(path).read_text())
    try:
        rows, problems = judge(texts, profiles, read_constants(), double)
    except InvalidRun as error:
        print(f"threadgroup limits: invalid run: {error}", file=sys.stderr)
        return EXIT_INVALID, ""
    print(format_table(rows))
    print(f"threadgroup limits: {'gate failed: ' + '; '.join(problems) if problems else 'gate met'}")
    return (EXIT_FAILED if problems else EXIT_MET), ""


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["--evaluate"]:
        code, message = evaluate_logs(arguments[1:])
        if message:
            print(f"{USAGE}\nerror: {message}" if code == EXIT_USAGE else message, file=sys.stderr)
        return code
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            print(f"{USAGE}\nerror: --control needs a value", file=sys.stderr)
            return EXIT_USAGE
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 2 or control not in (None, "no-collision", "double-need"):
        print(f"{USAGE}\nerror: expected BINARY OUTDIR [--control no-collision|double-need]", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir = arguments
    if not pathlib.Path(binary).is_file():
        print(f"{USAGE}\nerror: BINARY {binary!r} is not a file", file=sys.stderr)
        return EXIT_USAGE
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    import os
    summary = {"control": control}
    try:
        summary = run_rigs(binary, outdir, control, os.environ, read_constants())
        verdict = EXIT_FAILED if summary["problems"] else EXIT_MET
        print(format_table(summary["rows"]))
        reason = "; ".join(summary["problems"])
    except InvalidRun as error:
        verdict, reason = EXIT_INVALID, str(error)
    except Exception as error:  # noqa: BLE001 - any failure of this script is an invalid run, never a failed gate
        verdict, reason = EXIT_INVALID, f"{type(error).__name__}: {error}"
    summary["exit"], summary["reason"] = verdict, reason
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"threadgroup limits{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
