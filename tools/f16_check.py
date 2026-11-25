#!/usr/bin/env python3
"""F16 ticket 04: the runner of the F16 validation gates (plan / --run / --evaluate), on the model of tools/f15_check.py.

This file holds the MECHANICS only: no threshold and no key of its own.
  thresholds  tools/f16_thresholds.json (the 39 ids and their frozen values of decision 12; a value changes only by an owner
              decision, only downwards); the temporal row is the f13_f14_check.THRESHOLDS object of tools/f16_clip_check.py
  keys        tools/f16_keys/<ticket>.py, one module per ticket (schema in the docstring of tools/f16_keys/04.py): its keys, the
              keys it lands (ACTIVATES) and the evaluation kinds it adds (KINDS).  A key is `pending` until its owner activates it;
              a gate id is active when all its keys are; the temporal row is gate "temporal".

Modes (one `phosphor` process at a time, under the shared GPU lock of tools/gpu_lock.py, never wrapped in gpu_lock.py):
  (default)      plan: writes <out>/plan.json (every key, its state, its commands) and prints the commands; no process runs
  --run          capture every selected key that has a bench scene (and the captures its `needs` consume), serially, then evaluate
  --evaluate     evaluate existing captures (no GPU process)
Selection: --only KEY (repeatable), --report-only (the keys with "gated": false).
Capture options: --variant overflow (appends `--debug-meshlets 1 --debug-meshlets-corrupt count`, expects exit 1; valid only when
`meshlets.overflow_frames` equals the frame count, every meshlet failure names "overflow" and every other self-check line says PASS),
--family apple9 (appends `--force-family apple9`, keeps --pipeline-sync, checks `hardware.effective_capabilities`), --signal NAME
(replaces `--capture-linear-signal hdr`), --extra ARG (repeatable; an option already in the command has its value replaced).
Key kinds with a built-in backend: support (a capture checked for validity only), script (`zsh <script> <binary> <key dir> <rig>
[--control NAME]` inside the lock the runner holds: exit 0 = gate met, 1 = gate failed, any other = invalid run), ctest, self-check.
Every other kind is evaluated by the KINDS of the module that adds it; a key without an evaluator fails (no evaluator for its kind).
Expectation: a `pending` key is asserted to FAIL in --expect red (a pending key that passes is an unexpected green) and can never be
green; an active key must pass.  `--expect green` additionally requires every key active.

exit codes:
  0  expected state confirmed (red: pending keys fail and active keys pass; green: every key active and passing)
  1  unexpected result
  2  usage error (also a registry error, a missing renderer, a non-empty key folder)
  3  a negative control does not fail its gate (non-discriminating fixture)
  4  GPU busy: the lock is held or another GPU job runs
  5  internal error
  6  a capture failed or is invalid (exit status, fallback draws, forced overflow not forced, ...)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import gpu_lock  # noqa: E402
from f15_common import sha256_file  # noqa: E402

GpuBusy = gpu_lock.GpuBusy
EXIT_OK, EXIT_UNEXPECTED, EXIT_USAGE, EXIT_NON_DISCRIMINATING, EXIT_GPU_BUSY, EXIT_INTERNAL, EXIT_CAPTURE_FAILED = range(7)
EXIT_CODES_HELP = __doc__[__doc__.index("exit codes:"):]

KEYS_DIR = REPO / "tools" / "f16_keys"
THRESHOLDS_PATH = REPO / "tools" / "f16_thresholds.json"
RESOLUTION, FRAMES, CAPTURE_FRAME = "1280x720", 8, 7
OVERFLOW_ARGS = ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]
SIGNALS = ("hdr", "indirect-diffuse", "indirect-diffuse-filtered", "direct", "shadow", "shadow-position", "shadow-normal", "specular",
           "specular-filtered", "ao", "ao-filtered", "reactive", "cloud-transmittance", "opaque", "opaque-pyramid", "opaque-depth",
           "guide-albedo", "guide-normal", "guide-material", "guide-emission", "resolve-normal")
REQUIRED_FIELDS = ("gate", "kind", "owner", "threshold", "controls", "scene", "gated")
OPTIONAL_FIELDS = ("needs", "own_capture", "order", "extra", "rig", "script", "ctest", "self_check")


class RegistryError(RuntimeError):
    """A key registry or threshold file is malformed (usage error, exit 2)."""


class CaptureFailed(RuntimeError):
    """A capture or backend run failed or is invalid."""


# --- thresholds ---------------------------------------------------------------------------------------------------------------
def gate_key(gate_id):
    """The key of a gate id in the gates object of the threshold file: `OIT-1` -> `oit1`, `PAR-4b` -> `par4b`."""
    return gate_id.lower().replace("-", "")


def load_thresholds(path=THRESHOLDS_PATH):
    data = json.loads(pathlib.Path(path).read_text())
    ids = data.get("ids", [])
    if len(ids) != 39 or len(set(ids)) != 39:
        raise RegistryError(f"{path}: expected 39 distinct gate ids, found {len(ids)}")
    for gate_id in ids:
        if gate_key(gate_id) not in data.get("gates", {}):
            raise RegistryError(f"{path}: no thresholds for {gate_id}")
    return data


THRESHOLDS = load_thresholds()
GATE_IDS = tuple(THRESHOLDS["ids"])
TEMPORAL = "temporal"


def temporal_thresholds():
    """The F13.6 values of the temporal row: the object of tools/f13_f14_check.py (imported, never copied)."""
    import f13_f14_check
    return f13_f14_check.THRESHOLDS


# --- key registry -------------------------------------------------------------------------------------------------------------
class Registry:
    def __init__(self):
        self.keys = {}          # name -> spec (a copy, with "module" = the ticket whose file lists it)
        self.activated = set()  # keys landed by some module
        self.retired = set()    # placeholders retired by their owner's activation
        self.kinds = {}         # kind -> evaluator, from the KINDS of the modules
        self.modules = []       # ticket ids in load order


def _numbers(value, path=""):
    """Paths of every int / float (booleans excepted) inside a registry value: a registry never holds a number."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return []
    if isinstance(value, (int, float)):
        return [path or "<value>"]
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            found += _numbers(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            found += _numbers(v, f"{path}[{i}]")
    return found


def validate_key(name, spec, ticket, thresholds):
    where = f"key {name!r} of {ticket}"
    if not isinstance(spec, dict):
        raise RegistryError(f"{where}: not a dict")
    for field in REQUIRED_FIELDS:
        if field not in spec:
            raise RegistryError(f"{where}: missing field {field!r}")
    unknown = set(spec) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        raise RegistryError(f"{where}: unknown field(s) {sorted(unknown)}")
    numbers = _numbers(spec)
    if numbers:
        raise RegistryError(f"{where}: numbers in a registry entry ({numbers}); thresholds live in tools/f16_thresholds.json")
    if spec["gate"] is not None and spec["gate"] != TEMPORAL and spec["gate"] not in thresholds["ids"]:
        raise RegistryError(f"{where}: unknown gate {spec['gate']!r}")
    if not isinstance(spec["kind"], str) or not spec["kind"]:
        raise RegistryError(f"{where}: kind must be a non-empty string")
    if not isinstance(spec["owner"], str) or not spec["owner"] or " " in spec["owner"] or "," in spec["owner"]:
        raise RegistryError(f"{where}: owner must be ONE ticket id")
    if spec["threshold"] is not None and spec["threshold"] not in thresholds["gates"]:
        raise RegistryError(f"{where}: threshold {spec['threshold']!r} is not a key of the threshold file")
    if not isinstance(spec["controls"], list) or not all(isinstance(c, str) for c in spec["controls"]):
        raise RegistryError(f"{where}: controls must be a list of names")
    if spec["scene"] is not None and not isinstance(spec["scene"], str):
        raise RegistryError(f"{where}: scene must be a string or None")
    if not isinstance(spec["gated"], bool):
        raise RegistryError(f"{where}: gated must be a bool")


def load_registry(directory=KEYS_DIR, thresholds=None):
    """Load every `<ticket>.py` of `directory` in name order; validate keys, activations and the 39-id coverage."""
    thresholds = THRESHOLDS if thresholds is None else thresholds
    registry = Registry()
    activations = []
    for path in sorted(pathlib.Path(directory).glob("*.py"), key=lambda p: p.stem):
        ticket = path.stem
        spec = importlib.util.spec_from_file_location(f"f16_keys_{re.sub(r'[^0-9A-Za-z_]', '_', ticket)}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as error:  # noqa: BLE001 - a broken module is a registry error, reported with its name
            raise RegistryError(f"{path}: {type(error).__name__}: {error}") from error
        keys = getattr(module, "KEYS", None)
        if not isinstance(keys, dict):
            raise RegistryError(f"{path}: no KEYS dict")
        for name, entry in keys.items():
            validate_key(name, entry, ticket, thresholds)
            if name in registry.keys:
                raise RegistryError(f"key {name!r} is listed by both {registry.keys[name]['module']} and {ticket}")
            registry.keys[name] = dict(entry, module=ticket)
        for name in getattr(module, "ACTIVATES", []):
            activations.append((ticket, name))
        for kind, evaluator in getattr(module, "KINDS", {}).items():
            if kind in registry.kinds:
                raise RegistryError(f"evaluation kind {kind!r} is registered twice")
            registry.kinds[kind] = evaluator
        registry.modules.append(ticket)
    for ticket, name in activations:
        if name not in registry.keys:
            raise RegistryError(f"{ticket} activates {name!r}, which no module lists")
        if registry.keys[name]["owner"] != ticket:
            raise RegistryError(f"{ticket} activates {name!r}, which is owned by ticket {registry.keys[name]['owner']}")
        registry.activated.add(name)
        if name.startswith("pending:"):
            registry.retired.add(name)
    check_gate_coverage(registry, thresholds)
    return registry


def check_gate_coverage(registry, thresholds):
    """Every one of the 39 ids and the temporal row has at least one key; every id has at least one negative control."""
    for gate_id in [*thresholds["ids"], TEMPORAL]:
        keys = [n for n, s in registry.keys.items() if s["gate"] == gate_id and n not in registry.retired]
        if not keys:
            raise RegistryError(f"gate {gate_id} has no key")
        if not any(registry.keys[n]["controls"] for n in keys):
            raise RegistryError(f"gate {gate_id} has no negative control")


def key_state(registry, name):
    """support | retired | active | pending."""
    if registry.keys[name]["kind"] == "support":
        return "support"
    if name in registry.retired:
        return "retired"
    return "active" if name in registry.activated else "pending"


def gate_table(registry):
    """{gate id: {"active": bool, "keys": [names]}} for the 39 ids and the temporal row."""
    table = {}
    for gate_id in [*GATE_IDS, TEMPORAL]:
        keys = [n for n, s in registry.keys.items() if s["gate"] == gate_id and key_state(registry, n) in ("active", "pending")]
        table[gate_id] = {"keys": keys, "active": bool(keys) and all(key_state(registry, n) == "active" for n in keys)}
    return table


# --- selection and commands ---------------------------------------------------------------------------------------------------
def expand(registry, names):
    """`names` plus the keys they need, transitively, in first-seen order."""
    out = []

    def visit(name):
        if name in out:
            return
        out.append(name)
        for need in registry.keys[name].get("needs", []):
            if need not in registry.keys:
                raise RegistryError(f"key {name!r} needs {need!r}, which no module lists")
            visit(need)

    for name in names:
        visit(name)
    return out


def derive_rig_key(registry, name):
    """`<script key>/rig=NAME` is the script key run on another rig (DEC-6: 41 runs `dec-overflow/rig=decal-attached`); it shares the
    state of its base key.  Returns True when `name` was such a derived key (and registers it)."""
    base, separator, rig = name.partition("/rig=")
    if not separator or not rig or "/" in rig or base not in registry.keys or registry.keys[base]["kind"] != "script":
        return False
    registry.keys[name] = dict(registry.keys[base], rig=rig)
    if base in registry.activated:
        registry.activated.add(name)
    return True


def select(registry, only=(), report_only=False):
    for name in only:
        if name not in registry.keys and derive_rig_key(registry, name):
            continue
        if name not in registry.keys or name in registry.retired:
            raise RegistryError(f"unknown key {name!r}")
    names = list(only) if only else [n for n in registry.keys if n not in registry.retired]
    if report_only:
        names = [n for n in names if not registry.keys[n]["gated"] and registry.keys[n]["kind"] != "support"]
    return expand(registry, names)


def has_capture(spec):
    return spec["scene"] is not None and spec.get("own_capture", True)


def key_dir(out, name, suffix=""):
    return pathlib.Path(out) / (re.sub(r"[/:=]", "_", name) + suffix)


def option_groups(tokens):
    """[(option, [values])] of a flat token list; values never start with `--`."""
    groups = []
    for token in tokens:
        if token.startswith("--"):
            groups.append((token, []))
        elif groups:
            groups[-1][1].append(token)
        else:
            raise ValueError(f"value {token!r} before any option")
    return groups


def replace_options(command, tokens):
    """An option of `tokens` already in `command` has its values replaced (no duplicate); a new one goes before --capture-linear."""
    command = list(command)
    for option, values in option_groups(tokens):
        if option in command:
            start = command.index(option)
            end = start + 1
            while end < len(command) and not command[end].startswith("--"):
                end += 1
            command[start + 1:end] = values
        else:
            at = command.index("--capture-linear") if "--capture-linear" in command else len(command)
            command[at:at] = [option, *values]
    return command


def capture_command(binary, spec, folder, variant=None, signal=None, family=None, extras=()):
    """The exact single GPU process of one key (the ticket's capture command; the lit `/light=1` rigs carry their lighting fields)."""
    folder = pathlib.Path(folder)
    lit = "light=1" in spec["scene"].split("/")[1:]
    rt, shadows, lighting = ("on", "rt", "clustered") if lit else ("off", "off", "legacy")
    command = [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", spec["scene"],
               "--render-path", "visibility", "--geometry-path", "mesh", "--rt", rt, "--shadows", shadows, "--lighting", lighting,
               "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
               "--resolution", RESOLUTION, "--frames", str(FRAMES), "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync",
               "--no-gpu-timing", "--pipeline-sync", "--transparency", "on"]
    if spec.get("order"):
        command += ["--debug-oit-order", spec["order"]]
    command += ["--capture-linear", str(folder / "engine.pfm"), "--capture-linear-frame", str(CAPTURE_FRAME),
                "--capture-linear-signal", signal or "hdr",
                "--export-reference", str(folder / "snapshot"), "--export-reference-frame", str(CAPTURE_FRAME),
                "--report", str(folder / "report.json")]
    tokens = [*spec.get("extra", []), *extras]
    if tokens:
        command = replace_options(command, tokens)
    if family == "apple9":
        command += ["--force-family", "apple9"]
    if variant == "overflow":
        command += OVERFLOW_ARGS
    return command


def variant_suffix(variant=None, signal=None, family=None):
    return "".join(f"@{part}" for part in (variant, signal, family) if part)


# --- the GPU guard and the process runner ------------------------------------------------------------------------------------
def capture(command, log, timeout, expected=0):
    """One renderer process through run_checked (tests replace this)."""
    from run_checked import run_checked
    return run_checked(command, log, expected=expected, timeout=timeout)


def run_backend(command, log, timeout):
    """One backend process (a `script` or `ctest` key); returns its exit status (tests replace this)."""
    with pathlib.Path(log).open("wb") as output:
        return subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode


PIPELINES_FALLBACK_DRAWS = re.compile(r"PIPELINES .*?fallbacks \d+ \(draws (\d+)\)")


def fallback_draws(log_text):
    """Fallback draws of the LAST pipeline summary line of a capture log (None when the log has none)."""
    found = PIPELINES_FALLBACK_DRAWS.findall(log_text)
    return int(found[-1]) if found else None


def read_report(folder):
    path = pathlib.Path(folder) / "report.json"
    return json.loads(path.read_text()) if path.is_file() else None


def overflow_problems(returncode, log_text, report, frames=FRAMES):
    """Why a `--variant overflow` run is NOT a valid forced-overflow capture (empty list = valid)."""
    problems = []
    if returncode != 1:
        problems.append(f"exit {returncode}, expected 1" + (" (overflow not forced)" if returncode == 0 else ""))
    count = ((report or {}).get("meshlets") or {}).get("overflow_frames")
    if count != frames:
        problems.append(f"meshlets.overflow_frames is {count}, expected {frames}")
    summary = re.findall(r"^MESHLETS checks (\d+) \| failures (\d+) \| (PASS|FAIL)", log_text, re.M)
    if not summary or summary[-1][2] != "FAIL" or summary[-1][0] != summary[-1][1]:
        problems.append("the meshlet self-check does not report FAIL on every checked frame")
    for line in log_text.splitlines():
        if line.startswith("MESHLETS frame ") and "| FAIL" in line:
            reasons = [r.strip() for r in line.split("| FAIL", 1)[1].lstrip(" |").split(";") if r.strip()]
            if not reasons or any(not r.startswith("overflow") for r in reasons):
                problems.append(f"a meshlet failure that is not the forced overflow: {line.strip()[:120]}")
                break
    for line in log_text.splitlines():
        if not line.startswith("MESHLETS") and re.search(r"\bFAIL\b", line):
            problems.append(f"another self-check fails: {line.strip()[:120]}")
            break
    return problems


def capture_problems(name, spec, folder, status, variant=None, family=None):
    """Process-level evidence of one capture: exit, fallback draws, forced overflow, bench-scene presence, effective family."""
    folder = pathlib.Path(folder)
    log = folder / "engine.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    problems = []
    report = read_report(folder)
    if variant == "overflow":
        problems += overflow_problems(status.get("returncode"), text, report)
    elif not status.get("passed"):
        problems.append(f"capture failed: {status.get('failures')}")
    draws = fallback_draws(text)
    if draws is None or draws > 0:
        problems.append(f"capture served fallback pipelines (fallback draws {draws}); its image is not the engine's")
    if family == "apple9" and "apple9" not in str(((report or {}).get("hardware") or {}).get("effective_capabilities", "")).lower():
        problems.append("hardware.effective_capabilities is not apple9")
    scene = spec["scene"] or ""
    if report is not None and (scene.split("/")[0] == "oit-backdrop" or "bg=1" in scene.split("/")[1:]):
        if ((report.get("transparency") or {}).get("pass_present")) is not False:
            problems.append("report.transparency.pass_present must be false for a scene without blended surfaces")
    return problems


def run_captures(registry, names, args, out, binary, suffix):
    """Serial captures and backends under the lock; the GPU guard runs before EVERY process."""
    variant, family = args.variant, args.family
    jobs = [n for n in names if has_capture(registry.keys[n]) or (registry.keys[n]["kind"] in ("script", "ctest") and key_state(registry, n) == "active")]
    for n in jobs:  # before anything starts: a stale folder is a usage error
        folder = key_dir(out, n, suffix)
        if folder.exists() and any(folder.iterdir()):
            raise RegistryError(f"{folder} is not empty: choose a new --out")
    with gpu_lock.hold(blocking=False):
        for n in jobs:
            busy = gpu_lock.running_gpu_processes()
            if busy:
                raise GpuBusy(f"refusing to start {n}: other GPU jobs are running: {', '.join(busy)}")
            spec, folder = registry.keys[n], key_dir(out, n, suffix)
            folder.mkdir(parents=True, exist_ok=True)
            if spec["kind"] == "script":
                run_script(spec, n, folder, binary, args.timeout)
                continue
            if spec["kind"] == "ctest":
                run_ctest(spec, n, folder, binary, args.timeout)
                continue
            command = capture_command(binary, spec, folder, variant, args.signal, family, args.extra)
            status = capture(command, folder / "engine.log", args.timeout, 1 if variant == "overflow" else 0)
            problems = capture_problems(n, spec, folder, status, variant, family)
            if problems:
                raise CaptureFailed(f"{n}: {'; '.join(problems)}")


def script_rig(name, spec):
    """The rig a script key passes to its backend: `/rig=NAME` of the key name, else the key's own `rig`."""
    match = re.search(r"/rig=([^/]+)", name)
    return match.group(1) if match else spec.get("rig")


def run_script(spec, name, folder, binary, timeout):
    """`zsh <script> <binary> <folder> <rig> [--control NAME]`: the gate run, then one run per control (which must fail)."""
    rig = script_rig(name, spec)
    if not spec.get("script") or not rig:
        raise RegistryError(f"script key {name!r} has no script or no rig (set `rig` or name it `{name}/rig=NAME`)")
    script = str(REPO / spec["script"])
    result = {"exit": run_backend(["zsh", script, str(binary), str(folder), rig], folder / "backend.log", timeout), "controls": {}}
    if result["exit"] not in (0, 1):
        raise CaptureFailed(f"{name}: backend exit {result['exit']} is an invalid run")
    for control in spec["controls"]:
        control_dir = folder / f"control-{control}"
        control_dir.mkdir(parents=True, exist_ok=True)
        code = run_backend(["zsh", script, str(binary), str(control_dir), rig, "--control", control], control_dir / "backend.log", timeout)
        if code not in (0, 1):
            raise CaptureFailed(f"{name}: backend control {control} exit {code} is an invalid run")
        result["controls"][control] = code
    (folder / "script-result.json").write_text(json.dumps(result, indent=2) + "\n")


def run_ctest(spec, name, folder, binary, timeout):
    if not spec.get("ctest"):
        raise RegistryError(f"ctest key {name!r} has no `ctest` test name")
    code = run_backend(["ctest", "--test-dir", str(pathlib.Path(binary).parent), "-R", f"^{spec['ctest']}$", "--output-on-failure"],
                       folder / "ctest.log", timeout)
    (folder / "script-result.json").write_text(json.dumps({"exit": code, "controls": {}}, indent=2) + "\n")


# --- evaluation ---------------------------------------------------------------------------------------------------------------
def eval_support(context, name, spec, folder):
    return {"pass": True, "note": "capture valid (functional check only)"}


def eval_backend(context, name, spec, folder):
    """script / ctest: the recorded exit status of the gate run (0 met) and of every control (must be 1)."""
    path = pathlib.Path(folder) / "script-result.json"
    if not path.is_file():
        return {"pass": False, "reason": "no backend result recorded"}
    data = json.loads(path.read_text())
    return {"pass": data["exit"] == 0, "exit": data["exit"],
            "controls": {c: {"fails_gate": code == 1, "exit": code} for c, code in data.get("controls", {}).items()}}


def eval_self_check(context, name, spec, folder):
    log = pathlib.Path(folder) / "engine.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    pattern = spec.get("self_check")
    return {"pass": bool(pattern) and re.search(pattern, text, re.M) is not None and re.search(r"^EXIT 0$", text, re.M) is not None}


BUILTIN_EVALUATORS = {"support": eval_support, "script": eval_backend, "ctest": eval_backend, "self-check": eval_self_check}


def evaluate_key(registry, context, name, folder):
    spec = registry.keys[name]
    evaluator = registry.kinds.get(spec["kind"]) or BUILTIN_EVALUATORS.get(spec["kind"])
    if evaluator is None:
        return {"pass": False, "reason": f"no evaluator for kind {spec['kind']}"}
    return evaluator(context, name, spec, folder)


def expectation(state, mode, result):
    """A pending key is asserted to fail in red mode and is never green; an active key must pass."""
    if state == "support":
        return {"asserted": False, "met": True}
    if state == "pending":
        return {"asserted": True, "expected_pass": False, "met": (not result["pass"]) and mode == "red"}
    return {"asserted": True, "expected_pass": True, "met": bool(result["pass"])}


def verdict(entries, mode):
    """(status, exit code): non-discriminating controls first, then the expectation."""
    if any(not c.get("fails_gate", False) for e in entries for c in e.get("controls", {}).values()):
        return "BLOCKED_NON_DISCRIMINATING_FIXTURE", EXIT_NON_DISCRIMINATING
    if all(e["expectation"]["met"] for e in entries):
        return ("GREEN" if mode == "green" else "EXPECTED_RED_CONFIRMED"), EXIT_OK
    return ("RED" if mode == "green" else "UNEXPECTED_RESULT"), EXIT_UNEXPECTED


def evaluate(registry, names, out, mode, binary, suffix="", variant=None):
    context = {"out": pathlib.Path(out), "binary": binary, "variant": variant}
    entries = []
    for name in names:
        spec, state = registry.keys[name], key_state(registry, name)
        folder = key_dir(out, name, suffix)
        result = evaluate_key(registry, context, name, folder) if (state != "pending" or has_capture(spec) or folder.exists()) else {"pass": False, "reason": f"pending: ticket {spec['owner']}"}
        if state == "pending" and result["pass"] is False and "reason" not in result:
            result["reason"] = f"pending: ticket {spec['owner']}"
        controls = result.pop("controls", {})
        entries.append({"key": name, "gate": spec["gate"], "kind": spec["kind"], "state": state, "owner": spec["owner"],
                        "gated": spec["gated"], "result": result, "controls": controls, "expectation": expectation(state, mode, result)})
    return entries


# --- plan, manifest, report ---------------------------------------------------------------------------------------------------
def command_text(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def build_manifest(registry, binary, args, names):
    git = lambda *a: command_text(["git", "-C", str(REPO), *a])  # noqa: E731
    return {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "binary": str(binary),
            "binary_sha256": sha256_file(binary) if binary.is_file() else None,
            "tool_sha256": {"f16_check.py": sha256_file(REPO / "tools" / "f16_check.py"),
                            "f16_thresholds.json": sha256_file(THRESHOLDS_PATH),
                            **{f"f16_keys/{t}.py": sha256_file(KEYS_DIR / f"{t}.py") for t in registry.modules if (KEYS_DIR / f"{t}.py").is_file()}},
            "frames": FRAMES, "resolution": RESOLUTION, "variant": args.variant, "family": args.family, "signal": args.signal,
            "extra": list(args.extra), "thresholds": THRESHOLDS, "keys": names}


def plan_entries(registry, names, out, binary, args, suffix):
    plan = {}
    for name in names:
        spec = registry.keys[name]
        entry = {"state": key_state(registry, name), "owner": spec["owner"], "gate": spec["gate"], "kind": spec["kind"], "scene": spec["scene"],
                 "controls": spec["controls"], "gated": spec["gated"], "needs": spec.get("needs", [])}
        if has_capture(spec):
            entry["capture"] = capture_command(binary, spec, key_dir(out, name, suffix), args.variant, args.signal, args.family, args.extra)
        plan[name] = entry
    return plan


def markdown(manifest, entries, status, gates):
    lines = [f"# F16 gates: {status}", "", f"commit {manifest['commit']} (dirty {manifest['dirty']}); variant {manifest['variant']}", "",
             "| key | gate | state | pass | expectation met |", "|---|---|---|---|---|"]
    for e in entries:
        lines.append(f"| {e['key']} | {e['gate']} | {e['state']} | {e['result']['pass']} | {e['expectation']['met']} |")
    lines += ["", "| gate | active | keys |", "|---|---|---|"]
    for gate_id, row in gates.items():
        lines.append(f"| {gate_id} | {row['active']} | {len(row['keys'])} |")
    return "\n".join(lines) + "\n"


# --- main ---------------------------------------------------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, epilog=EXIT_CODES_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=pathlib.Path, default=REPO / "build/release/phosphor")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "build/f16-check")
    parser.add_argument("--keys-dir", type=pathlib.Path, default=KEYS_DIR, help="registry modules (tests use a temporary directory)")
    parser.add_argument("--only", action="append", default=[], help="a key name (repeatable)")
    parser.add_argument("--report-only", action="store_true", help="select the keys with gated: false")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="capture every selected key serially, then evaluate")
    mode.add_argument("--evaluate", action="store_true", help="evaluate existing captures (no GPU process)")
    parser.add_argument("--expect", choices=["red", "green"], default="red")
    parser.add_argument("--variant", choices=["overflow"], default=None)
    parser.add_argument("--family", choices=["apple9"], default=None)
    parser.add_argument("--signal", choices=SIGNALS, default=None)
    parser.add_argument("--extra", action="append", default=[], help="one token of an extra capture option (repeatable)")
    parser.add_argument("--timeout", type=float, default=300)
    return parser


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.keys_dir)
        names = select(registry, args.only, args.report_only)
        option_groups(args.extra)
    except (RegistryError, ValueError) as error:
        parser.error(str(error))
    out, binary = args.out.resolve(), args.binary.resolve()
    suffix = variant_suffix(args.variant, args.signal, args.family)
    gates = gate_table(registry)
    manifest = build_manifest(registry, binary, args, names)
    if not args.run and not args.evaluate:
        out.mkdir(parents=True, exist_ok=True)
        plan = {"state": "NOT_EXECUTED", **manifest, "gates": gates, "plan": plan_entries(registry, names, out, binary, args, suffix)}
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        for name, entry in plan["plan"].items():
            print(f"# {name}: {entry['state']} (ticket {entry['owner']}, gate {entry['gate']})")
            if "capture" in entry:
                print(" ".join(entry["capture"]))
        pending = sorted(g for g, row in gates.items() if not row["active"])
        print(f"NOT_EXECUTED: planned {len(names)} keys, {len(pending)} of {len(gates)} gates pending, plan at {out / 'plan.json'}")
        return EXIT_OK
    if args.run:
        if not binary.is_file():
            parser.error("--run requires an existing compiled renderer; this runner never builds")
        try:
            run_captures(registry, names, args, out, binary, suffix)
        except RegistryError as error:
            parser.error(str(error))
    for name in names:  # a capture that was not valid is never evaluated
        spec = registry.keys[name]
        folder = key_dir(out, name, suffix)
        if args.evaluate and has_capture(spec) and not (folder / "engine.log").is_file() and key_state(registry, name) != "pending":
            raise CaptureFailed(f"{name}: no capture in {folder}")
    entries = evaluate(registry, names, out, args.expect, binary, suffix, args.variant)
    status, code = verdict(entries, args.expect)
    manifest["state"] = status
    document = {**manifest, "mode": args.expect, "status": status, "gates": gates, "entries": entries}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "results.json").write_text(json.dumps(document, indent=2) + "\n")
    (out / "summary.md").write_text(markdown(manifest, entries, status, gates))
    print(markdown(manifest, entries, status, gates))
    print(f"{status} (exit {code})")
    return code


def main(argv=None):
    """Run and map every failure to its documented exit code."""
    try:
        return run(argv)
    except SystemExit:
        raise  # argparse: usage error (2) or --help (0)
    except GpuBusy as error:
        print(f"GPU busy: {error}", file=sys.stderr)
        return EXIT_GPU_BUSY
    except CaptureFailed as error:
        print(str(error), file=sys.stderr)
        return EXIT_CAPTURE_FAILED
    except RegistryError as error:
        print(f"usage: {error}", file=sys.stderr)
        return EXIT_USAGE
    except Exception:  # noqa: BLE001 - every other failure is an internal error, never a gate result
        traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
