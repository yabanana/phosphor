#!/usr/bin/env python3
"""F17 runner (ticket 09a): turns the registered keys (tools/f17_keys/*.py) into application command lines, runs them one
at a time under the GPU lock, evaluates every capture folder and writes one results.json that records the negative controls.

  plan      [--keys-dir D] [--only K]... [--owner T]... [--variant V] [--binary P] [--out D] [--argv-json F]
  run       [--keys-dir D] --binary P --out D [--only K]... [--variant V] [--timeout S] [--wait-lock]
  evaluate  [--keys-dir D] --out D [--only K]... [--variant V]
  control   [--keys-dir D] --out D --key K --control C

Exit codes: 0 expected state, 1 a gate is red, 2 usage or registry error, 3 a negative control does not fail its gate,
4 GPU busy, 5 internal error, 6 a capture failed. The key format is documented in tools/f17_keys/09a.py.
Correctness runs take tools/gpu_lock.py through this runner and nothing else: never wrap it in heavy_lock.py or gpu_lock.py.
"""
import argparse
import array
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.modules.setdefault("f17_check", sys.modules[__name__])

import f17_registry  # noqa: E402
import gpu_lock  # noqa: E402
from run_checked import run_checked  # noqa: E402

EXIT_OK, EXIT_UNEXPECTED, EXIT_USAGE, EXIT_NON_DISCRIMINATING, EXIT_GPU_BUSY, EXIT_INTERNAL, EXIT_CAPTURE_FAILED = range(7)

GpuBusy = gpu_lock.GpuBusy
SCHEMA = "phos.f17-check.v1"
KEYS_DIR = REPO / "tools" / "f17_keys"
THRESHOLDS_PATH = REPO / "tools" / "f17_thresholds.json"
DEFAULT_OUT = REPO / "build" / "f17-check"
DEFAULT_TIMEOUT = 300
MISS_LINE = r"\[INFO\] \[[^\]]+\] \S+/pipeline_cache\.cpp:\d+: Pipeline archive miss: .+ \(Failed with error: .*"

FIELDS = ("gate", "owner", "argv", "outputs", "sequence_frames", "controls", "cpu_controls", "needs", "numpy", "timeout",
          "evaluate")
RUNNER_OPTIONS = ("--capture-linear", "--capture-linear-sequence", "--capture", "--report")
OUTPUT_KINDS = ("linear", "png", "report", "sequence")


class RegistryError(Exception):
    """A key or the registry breaks the rules of the key format: exit 2 and the message as one line."""


class UsageError(Exception):
    """A usage error that is not a registry error (unknown key, no results file, ...): exit 2."""


class Refused(GpuBusy):
    """The guard before a process found another GPU job: the message is printed as it is."""


# ---------------------------------------------------------------- key format

def option_groups(tokens):
    """[(option, values)]: an element that starts with `--` followed by the elements up to the next such element."""
    groups = []
    for token in tokens:
        if token.startswith("--"):
            groups.append((token, []))
        elif groups:
            groups[-1][1].append(token)
    return groups


def apply_control(argv, tokens):
    """An option of `tokens` already in `argv` has the values of its first occurrence replaced; any other is appended."""
    command = list(argv)
    for option, values in option_groups(tokens):
        if option in command:
            start = command.index(option)
            end = start + 1
            while end < len(command) and not command[end].startswith("--"):
                end += 1
            command[start + 1:end] = values
        else:
            command += [option, *values]
    return command


def _twice(tokens):
    seen = set()
    for token in tokens:
        if token.startswith("--"):
            if token in seen:
                return token
            seen.add(token)
    return None


def _is_str_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _control_tokens(value):
    """The tokens of a control (a list, or the `argv` of a dict), or None when the value has no valid shape."""
    if isinstance(value, list):
        return value if _is_str_list(value) else None
    if isinstance(value, dict) and _is_str_list(value.get("argv")):
        return value["argv"]
    return None


def validate_spec(name, spec):
    """Raise RegistryError("key <name>: <reason>") for the first broken rule of the key format."""
    def refuse(reason):
        raise RegistryError("key %s: %s" % (name, reason))

    if not isinstance(spec, dict):
        refuse("bad spec")
    for field in spec:
        if field != "threshold" and field not in FIELDS:
            refuse("unknown field %s" % field)
    if "threshold" in spec:
        refuse("threshold belongs to the gate object of the ticket")
    outputs = spec.get("outputs")
    sequence = isinstance(outputs, list) and "sequence" in outputs
    for field in ("gate", "owner", "argv", "outputs") + (("sequence_frames",) if sequence else ()) + ("evaluate",):
        if field not in spec:
            refuse("missing field %s" % field)
    if not isinstance(spec["gate"], str):
        refuse("bad field gate")
    if not isinstance(spec["owner"], str):
        refuse("bad field owner")
    if not _is_str_list(spec["argv"]):
        refuse("bad field argv")
    if not isinstance(outputs, list) or any(kind not in OUTPUT_KINDS for kind in outputs):
        refuse("bad field outputs")
    if "sequence_frames" in spec and not (sequence and _is_int(spec["sequence_frames"]) and spec["sequence_frames"] >= 1):
        refuse("bad field sequence_frames")
    controls = spec.get("controls", {})
    if not isinstance(controls, dict):
        refuse("bad field controls")
    if not isinstance(spec.get("cpu_controls", False), bool):
        refuse("bad field cpu_controls")
    if not _is_str_list(spec.get("needs", [])):
        refuse("bad field needs")
    if not isinstance(spec.get("numpy", False), bool):
        refuse("bad field numpy")
    if "timeout" in spec and not (_is_int(spec["timeout"]) and spec["timeout"] > 0):
        refuse("bad field timeout")
    if not callable(spec["evaluate"]):
        refuse("bad field evaluate")

    argv = spec["argv"]
    for option in RUNNER_OPTIONS:
        if option in argv:
            refuse("argv holds %s: the runner adds it" % option)
    if ("linear" in outputs or sequence) and "--resolution" not in argv:
        refuse("argv lacks --resolution")
    if "linear" in outputs and "--capture-linear-frame" not in argv:
        refuse("argv lacks --capture-linear-frame")
    if "linear" in outputs and sequence:
        refuse("outputs: linear and sequence exclude each other")
    repeated = _twice(argv)
    if repeated:
        refuse("argv holds %s twice" % repeated)
    for control, value in controls.items():
        tokens = _control_tokens(value)
        if tokens is None or not isinstance(control, str):
            refuse("bad field controls")
        if isinstance(value, dict):
            if set(value) - {"argv", "expect_exit", "expect_regex"} or not _is_int(value.get("expect_exit")) \
                    or value["expect_exit"] == 0 or not isinstance(value.get("expect_regex", ""), str):
                refuse("bad field controls")
        repeated = _twice(tokens)
        if repeated:
            refuse("control %s holds %s twice" % (control, repeated))
        for option in RUNNER_OPTIONS:
            if option in tokens:
                refuse("control %s holds %s: the runner adds it" % (control, option))
        if not tokens or not tokens[0].startswith("--"):
            refuse("control %s: value before any option" % control)
        if not re.fullmatch(r"[a-z0-9-]+", control):
            refuse("control name %s" % control)
    if name.endswith("@apple9") and not any(a == "--force-family" and b == "apple9" for a, b in zip(argv, argv[1:])):
        refuse("argv lacks --force-family apple9")
    if not controls and not spec.get("cpu_controls", False):
        refuse("no negative control")


def validate_registry(keys):
    """Every `needs` names a loaded key (whatever its variant) and no key lies on a cycle."""
    for name in sorted(keys):
        for needed in keys[name].get("needs", []):
            if needed not in keys:
                raise RegistryError("key %s: needs unknown key %s" % (name, needed))
    for name in sorted(keys):
        seen, stack = set(), list(keys[name].get("needs", []))
        while stack:
            current = stack.pop()
            if current == name:
                raise RegistryError("key %s: needs cycle" % name)
            if current not in seen:
                seen.add(current)
                stack += keys[current].get("needs", [])


def load_registry(keys_dir):
    try:
        keys = f17_registry.load(str(keys_dir))
    except Exception as error:  # noqa: BLE001
        raise RegistryError("registry: %s: %s" % (type(error).__name__, error))
    for name in sorted(keys):
        validate_spec(name, keys[name])
    validate_registry(keys)
    return keys


# ---------------------------------------------------------------- selection, commands, bytes

def select_keys(keys, only=(), variant=None, owners=()):
    """The selected key names in run order: the variant rule, `--only`, then (without owners) the keys they need."""
    pool = [n for n in keys if (n.endswith("@" + variant) if variant else "@" not in n)]
    for name in only:
        if name not in pool:
            raise UsageError("unknown key %s" % name)
    chosen = set(only) if only else set(pool)
    if owners:
        chosen = {n for n in chosen if keys[n]["owner"] in owners}
        for owner in owners:
            if not any(keys[n]["owner"] == owner for n in chosen):
                raise UsageError("no key of owner %s" % owner)
    else:
        stack = list(chosen)
        while stack:
            for needed in keys[stack.pop()].get("needs", []):
                if needed not in chosen:
                    chosen.add(needed)
                    stack.append(needed)
    placed, remaining = [], sorted(chosen)
    while remaining:
        ready = [n for n in remaining if all(m in placed or m not in chosen for m in keys[n].get("needs", []))]
        if not ready:
            raise RegistryError("key %s: needs cycle" % remaining[0])
        placed.append(ready[0])
        remaining.remove(ready[0])
    return placed


def output_tokens(spec, folder):
    tokens = []
    for kind in spec["outputs"]:
        if kind == "linear":
            tokens += ["--capture-linear", "%s/engine.pfm" % folder]
        elif kind == "sequence":
            tokens += ["--capture-linear-sequence", "%s/sequence" % folder]
        elif kind == "png":
            tokens += ["--capture", "%s/engine.png" % folder]
        elif kind == "report":
            tokens += ["--report", "%s/report.json" % folder]
    return tokens


def build_runs(name, spec, binary, out):
    """The processes of one key: the main run, then every device control in `controls` order.

    Each run is {"id", "control", "kind" (main, capture or process), "folder", "command"}."""
    key_folder = "%s/%s" % (out, name)
    runs = []

    def add(run_id, control, kind, folder, argv, value):
        command = [binary, *argv, *output_tokens(spec, folder)]
        run = {"id": run_id, "control": control, "kind": kind, "folder": folder,
               "command": [part.replace("{FOLDER}", folder) for part in command]}
        if kind == "process":
            run["expect_exit"] = value["expect_exit"]
            run["expect_regex"] = value.get("expect_regex")
        runs.append(run)

    add(name, None, "main", key_folder, spec["argv"], None)
    for control, value in spec.get("controls", {}).items():
        folder = "%s/control-%s" % (key_folder, control)
        if isinstance(value, dict):
            add("%s#%s" % (name, control), control, "process", folder, apply_control(spec["argv"], value["argv"]), value)
        else:
            add("%s#%s" % (name, control), control, "capture", folder, apply_control(spec["argv"], value), None)
    return runs


def planned_bytes(spec):
    """runs * frames * width * height * 12: an upper bound of the linear payload (0 for a key without such an output)."""
    outputs = spec["outputs"]
    if "sequence" in outputs:
        frames = spec["sequence_frames"]
    elif "linear" in outputs:
        frames = 1
    else:
        return 0
    argv = spec["argv"]
    match = re.fullmatch(r"(\d+)x(\d+)", argv[argv.index("--resolution") + 1])
    return (1 + len(spec.get("controls", {}))) * frames * int(match.group(1)) * int(match.group(2)) * 12


# ---------------------------------------------------------------- readers

PFM_HEADER = re.compile(rb"PF\n([1-9][0-9]*) ([1-9][0-9]*)\n-1\.0\n")


def read_pfm(path):
    """(width, height, array.array('f')) of a linear capture: top row first, three values per pixel; ValueError otherwise."""
    data = Path(path).read_bytes()
    header = PFM_HEADER.match(data)
    if header is None:
        raise ValueError("%s: not a little-endian PFM header" % path)
    width, height = int(header.group(1)), int(header.group(2))
    payload = data[header.end():]
    if len(payload) != width * height * 12:
        raise ValueError("%s: %d payload bytes, expected %d" % (path, len(payload), width * height * 12))
    flat = array.array("f")
    flat.frombytes(payload)
    if sys.byteorder == "big":
        flat.byteswap()
    pixels = array.array("f")
    for row in range(height - 1, -1, -1):
        pixels.extend(flat[row * width * 3:(row + 1) * width * 3])
    return width, height, pixels


def differing_pixels(a, b):
    """The number of pixels with at least one float32 of different bits; ValueError when the sizes differ."""
    if a[:2] != b[:2]:
        raise ValueError("sizes differ: %dx%d and %dx%d" % (a[0], a[1], b[0], b[1]))
    left, right = a[2].tobytes(), b[2].tobytes()
    return sum(1 for i in range(a[0] * a[1]) if left[i * 12:(i + 1) * 12] != right[i * 12:(i + 1) * 12])


def read_report(path):
    report = json.loads(Path(path).read_text())
    if not isinstance(report, dict):
        raise ValueError("%s: the report is not a JSON object" % path)
    return report


def sequence_files(folder):
    return sorted(Path(folder, "sequence").glob("frame-*.pfm"), key=lambda item: item.name)


# ---------------------------------------------------------------- modes

def mode_plan(args):
    keys = load_registry(args.keys_dir)
    names = select_keys(keys, args.only, args.variant, args.owner)
    entries, total = [], 0
    for name in names:
        spec = keys[name]
        print("KEY %s gate %s" % (name, spec["gate"]))
        for run in build_runs(name, spec, args.binary, args.out):
            label = "RUN" if run["control"] is None else "CONTROL %s" % run["control"]
            print("%s %s" % (label, json.dumps(run["command"])))
            entries.append({"id": run["id"], "argv": run["command"][1:]})
        planned = planned_bytes(spec)
        total += planned
        print("BYTES %s %d" % (name, planned))
    print("TOTAL BYTES %d" % total)
    if args.argv_json:
        Path(args.argv_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.argv_json).write_text(json.dumps({"entries": entries}, indent=2) + "\n")
    return EXIT_OK


def read_thresholds():
    """{gate id: machine value} from tools/f17_thresholds.json ({} when the file is absent)."""
    if not THRESHOLDS_PATH.exists():
        return {}
    try:
        gates = json.loads(THRESHOLDS_PATH.read_text())["gates"]
        if not isinstance(gates, dict):
            raise ValueError("gates is not an object")
    except (ValueError, KeyError, TypeError, OSError):
        raise UsageError("bad thresholds file %s" % THRESHOLDS_PATH)
    return {gate: entry["value"] for gate, entry in gates.items() if isinstance(entry, dict) and "value" in entry}


def move_stale(out):
    """An out folder that is not empty is renamed to <out>.stale-<k> (the smallest k >= 1 not in use); nothing is deleted."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        k = 1
        while Path("%s.stale-%d" % (out, k)).exists():
            k += 1
        target = Path("%s.stale-%d" % (out, k))
        out.rename(target)
        print("STALE moved to %s" % target)


def capture(run, timeout, env):
    """One process through run_checked; an OSError at start is a failed run, never a crash."""
    process = run["kind"] == "process"
    regex = run.get("expect_regex")
    try:
        return run_checked(run["command"], Path(run["folder"]) / "log.txt", expected=run["expect_exit"] if process else 0,
                           required=[regex] if process and regex else [], timeout=timeout, env=env,
                           allowed_error_lines=(MISS_LINE,))
    except OSError as error:
        return {"passed": False, "failures": ["cannot start %s: %s" % (run["command"][0], error)]}


def outcome(spec, run, status, missing=None):
    """(passed, reason) of one run from its run_checked status; the sequence count is taken again from the folder."""
    if missing:
        return False, missing
    passed = bool(status.get("passed"))
    reason = None
    if not passed:
        reason = "; ".join(str(item) for item in status.get("failures") or []) or "status passed false"
    if run["kind"] != "process" and "sequence" in spec["outputs"]:
        count = len(sequence_files(run["folder"]))
        if count != spec["sequence_frames"]:
            if passed:
                reason = "sequence wrote %d files, key declares %d" % (count, spec["sequence_frames"])
            passed = False
    return passed, reason


def stored_status(run):
    """(status dict or None, reason when there is none): the file run_checked wrote beside the log of the run."""
    folder = Path(run["folder"])
    if not folder.is_dir():
        return None, "missing folder %s" % folder
    path = folder / "log.txt.status.json"
    try:
        status = json.loads(path.read_text())
        if isinstance(status, dict):
            return status, None
    except (OSError, ValueError):
        pass
    return None, "missing status %s" % path


def folder_bytes(folder):
    folder = Path(folder)
    return sum(item.stat().st_size for item in folder.rglob("*") if item.is_file()) if folder.is_dir() else 0


def archive_misses(log):
    log = Path(log)
    if not log.is_file():
        return 0
    return sum(1 for line in log.read_text(errors="replace").splitlines() if re.fullmatch(MISS_LINE, line))


def call_evaluator(context, name, spec, folder):
    """(result, None) or (None, reason): the evaluator never starts a process; an exception makes the key `error`."""
    try:
        result = spec["evaluate"](context, name, spec, Path(folder))
    except Exception as error:  # noqa: BLE001
        return None, "evaluator raised %s: %s" % (type(error).__name__, error)
    if not isinstance(result, dict) or not isinstance(result.get("pass"), bool):
        return None, "evaluator returned no pass"
    return result, None


def judge_key(context, name, spec, runs, outcomes, states):
    """(state, result, controls) of one key; `outcomes` maps a run id to (passed, reason)."""
    failed = next((outcomes[run["id"]][1] for run in runs if run["kind"] != "process" and not outcomes[run["id"]][0]), None)
    if failed is None:
        failed = next(("needed key %s capture-failed" % needed for needed in sorted(spec.get("needs", []))
                       if states.get(needed) == "capture-failed"), None)
    if failed is not None:
        return "capture-failed", {"pass": False, "reason": failed}, {}

    def error(reason):
        return "error", {"pass": False, "reason": reason}, {}

    result, reason = call_evaluator(context, name, spec, runs[0]["folder"])
    if reason:
        return error(reason)
    controls = {}
    for run in runs[1:]:
        if run["kind"] == "process":
            controls[run["control"]] = {"fails_gate": outcomes[run["id"]][0], "source": "process"}
            continue
        judged, reason = call_evaluator(context, name, spec, run["folder"])
        if reason:
            return error(reason)
        controls[run["control"]] = {"fails_gate": not judged["pass"], "source": "device"}
    for control, record in (result.get("controls") or {}).items():
        if control in controls:
            return error("evaluator returned device control %s" % control)
        controls[control] = {**record, "source": "evaluator"}
    if not controls or any(not record.get("fails_gate") for record in controls.values()):
        return "non-discriminating", result, controls
    return ("green" if result["pass"] else "red"), result, controls


def finish(args, keys, names, runs_by_key, outcomes, binary, sha, thresholds):
    """Evaluate every selected key, write results.json, print the state lines; returns the exit code."""
    out = Path(args.out)
    context = {"out": out, "binary": Path(binary) if binary else None, "repo": REPO, "variant": args.variant,
               "thresholds": thresholds}
    states, records = {}, []
    for name in names:
        spec, runs = keys[name], runs_by_key[name]
        state, result, controls = judge_key(context, name, spec, runs, outcomes[name], states)
        states[name] = state
        records.append({"key": name, "gate": spec["gate"], "owner": spec["owner"], "state": state,
                        "threshold": thresholds.get(spec["gate"]), "argv": runs[0]["command"][1:], "result": result,
                        "controls": controls, "planned_bytes": planned_bytes(spec),
                        "written_bytes": folder_bytes(runs[0]["folder"]),
                        "archive_misses": archive_misses(Path(runs[0]["folder"]) / "log.txt")})
    records.sort(key=lambda record: record["key"])
    seen = {record["state"] for record in records}
    code = next((exit_code for state, exit_code in (("capture-failed", EXIT_CAPTURE_FAILED), ("error", EXIT_INTERNAL),
                                                    ("non-discriminating", EXIT_NON_DISCRIMINATING),
                                                    ("red", EXIT_UNEXPECTED)) if state in seen), EXIT_OK)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"schema": SCHEMA, "binary": binary, "binary_sha256": sha, "keys": records,
                                                  "exit": code}, indent=2, default=str) + "\n")
    for record in records:
        print("%s %s" % (record["state"], record["key"]))
    print("GREEN" if code == EXIT_OK else "RED (exit %d)" % code)
    return code


def mode_run(args):
    keys = load_registry(args.keys_dir)
    names = select_keys(keys, args.only, args.variant)
    thresholds = read_thresholds()
    if not os.path.isfile(args.binary):
        raise UsageError("binary %s is not a file" % args.binary)
    out = Path(args.out)
    move_stale(out)
    for name in names:
        if keys[name].get("numpy"):
            try:
                import numpy  # noqa: F401
            except ImportError:
                raise UsageError("key %s: needs numpy: start the runner with {NPY}" % name)
    runs_by_key = {name: build_runs(name, keys[name], args.binary, str(out)) for name in names}
    env = dict(os.environ, SDL_MAC_BACKGROUND_APP="1", SDL_WINDOW_ACTIVATE_WHEN_SHOWN="0")
    os.chdir(REPO)
    outcomes = {name: {} for name in names}
    try:
        with gpu_lock.hold(blocking=bool(args.wait_lock)):
            for name in names:
                spec = keys[name]
                timeout = args.timeout if args.timeout is not None else spec.get("timeout", DEFAULT_TIMEOUT)
                for run in runs_by_key[name]:
                    busy = gpu_lock.running_gpu_processes()
                    if busy:
                        raise Refused("refusing to start %s: other GPU jobs are running: %s" % (run["id"], ", ".join(busy)))
                    status = capture(run, timeout, env)
                    outcomes[name][run["id"]] = outcome(spec, run, status)
    except Refused as error:
        print(error, file=sys.stderr)
        return EXIT_GPU_BUSY
    except GpuBusy as error:
        print("GPU busy: %s" % error, file=sys.stderr)
        return EXIT_GPU_BUSY
    sha = hashlib.sha256(Path(args.binary).read_bytes()).hexdigest()
    return finish(args, keys, names, runs_by_key, outcomes, args.binary, sha, thresholds)


def read_results(path):
    """The JSON object of a results file, or None when the file is absent, not JSON or not an object."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def mode_evaluate(args):
    keys = load_registry(args.keys_dir)
    names = select_keys(keys, args.only, args.variant)
    thresholds = read_thresholds()
    old = read_results(Path(args.out) / "results.json") or {}
    binary = old.get("binary") if isinstance(old.get("binary"), str) else None
    sha = old.get("binary_sha256") if isinstance(old.get("binary_sha256"), str) else None
    runs_by_key = {name: build_runs(name, keys[name], binary or "{APP}", args.out) for name in names}
    outcomes = {name: {} for name in names}
    for name in names:
        for run in runs_by_key[name]:
            status, missing = stored_status(run)
            outcomes[name][run["id"]] = outcome(keys[name], run, status, missing)
    return finish(args, keys, names, runs_by_key, outcomes, binary, sha, thresholds)


def mode_control(args):
    load_registry(args.keys_dir)
    path = Path(args.out) / "results.json"
    data = read_results(path)
    if data is None:
        raise UsageError("no results file %s" % path)
    record = next((item for item in data.get("keys", []) if isinstance(item, dict) and item.get("key") == args.key), None)
    controls = record.get("controls") if record else None
    if not isinstance(controls, dict) or not isinstance(controls.get(args.control), dict):
        raise UsageError("no record of control %s of key %s" % (args.control, args.key))
    if controls[args.control].get("fails_gate"):
        print("CONTROL FAILS %s %s" % (args.key, args.control))
        return EXIT_UNEXPECTED
    print("CONTROL PASSES %s %s" % (args.key, args.control))
    return EXIT_OK


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)

    def common(sub, selection=True):
        sub.add_argument("--keys-dir", default=str(KEYS_DIR), help="registry modules (tests use a temporary directory)")
        if selection:
            sub.add_argument("--only", action="append", default=[], help="restrict the selection to this key (repeatable)")
            sub.add_argument("--variant", default=None, help="select the keys whose name ends in @VARIANT")

    plan = modes.add_parser("plan", help="print the commands and the planned bytes; start nothing")
    common(plan)
    plan.add_argument("--owner", action="append", default=[], help="keep the keys of this ticket id (repeatable)")
    plan.add_argument("--binary", default="{APP}")
    plan.add_argument("--out", default=str(DEFAULT_OUT))
    plan.add_argument("--argv-json", default=None, help="write the argument lists for the launch-argument checker")
    run = modes.add_parser("run", help="capture every selected key under the GPU lock, evaluate, write results.json")
    common(run)
    run.add_argument("--binary", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--timeout", type=float, default=None, help="seconds per process, replaces every key timeout")
    run.add_argument("--wait-lock", action="store_true", help="wait for the GPU lock instead of refusing")
    evaluate = modes.add_parser("evaluate", help="evaluate the folders of an earlier run")
    common(evaluate)
    evaluate.add_argument("--out", required=True)
    control = modes.add_parser("control", help="exit 1 when a control of results.json fails its gate")
    common(control, selection=False)
    control.add_argument("--out", required=True)
    control.add_argument("--key", required=True)
    control.add_argument("--control", required=True)
    return parser


def main(argv):
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else (EXIT_OK if stop.code is None else EXIT_USAGE)
    for option in ("out", "keys_dir", "argv_json", "binary"):
        value = getattr(args, option, None)
        if value and value != "{APP}":
            setattr(args, option, os.path.abspath(value))
    try:
        return {"plan": mode_plan, "run": mode_run, "evaluate": mode_evaluate, "control": mode_control}[args.mode](args)
    except (RegistryError, UsageError) as error:
        print(error, file=sys.stderr)
        return EXIT_USAGE
    except Exception as error:  # noqa: BLE001
        print("internal: %s: %s" % (type(error).__name__, error), file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
