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
`meshlets.overflow_frames` equals the frame count, every meshlet failure names "overflow", every other self-check line says PASS and
`transparency.order_shortfall_frames` is present and 0 -- F16 closure OIT5: guard = detection, bound proven), every capture whose report
has `transparency.order_shortfall_frames` must have it 0 (a short transparent order ICB never ships an image),
--family apple9 (appends `--force-family apple9`, keeps --pipeline-sync, checks `hardware.effective_capabilities`), --signal NAME
(replaces `--capture-linear-signal hdr`), --extra ARG (repeatable; an option already in the command has its value replaced).
--family and --extra also reach the script and self-check keys (closure attempt 7, WP EXCL): a script backend is given a wrapper of the
binary that appends them to every renderer process (ForwardedBinary), a self-check command ends with them; under --family apple9 a
backend run without a renderer process through the wrapper, or with a report that is not effective apple9, is invalid.  The folders
of a --family apple9 run live in `<out>/family-apple9/` (key_dir).  --validate reaches them too (WP EXCL decision 2): the backend gets
VALIDATE_ENV, the wrapper keeps shader validation on every renderer process (decision D1: RT ones too), adds `--pipeline-sync` to a
shader-validated process unless the key is an async-readiness rig (`async`: true with `async_why`, judged on validation only) and copies
the renderer stderr, which the shared allowlist judges (run_script, run_self_check); a backend that strips the layers from every renderer
process is not a validated run.
A capture's fallback draws are judged on the frames its evidence holds (process_fallback_draws, report pipelines.lastFallbackFrame).
A key's `omit` (list of `--option` names) removes those options and their values from the capture command (ticket 31a: the held-frame
key runs without `--pipeline-sync`); the forced-overflow check compares `meshlets.overflow_frames` to the `--frames` value of the command.
A key's `folder_extra` (option and value tokens like `extra`) takes its VALUE tokens as paths relative to the key's own capture folder
(ticket 17: `--volume-oracle oracle --export-fog fog` give every capture its own directories); it is applied after `extra` and --extra.
Key kinds with a built-in backend: support (a capture checked for validity only), script (`zsh <script> <binary> <key dir> <rig>
[--control NAME]` inside the lock the runner holds: exit 0 = gate met, 1 = gate failed, any other = invalid run), ctest, self-check.
A `ctest` key (ticket 30, brief 30b) names one ctest test in `ctest`: the gate run is `ctest --test-dir <binary's directory> -R ^<name>$
--output-on-failure --output-junit <key dir>/ctest.xml` without PHOSPHOR_F16_CONTROL in the environment, then one run per control in
`<key dir>/control-<control>` with PHOSPHOR_F16_CONTROL=<control> (the test reads it and must fail); a run counts only when its junit file
holds exactly that one test, passed, or failed with CTest's message "Failed" (never a timeout, a crash, a skip or a start failure), in
agreement with ctest's exit status; anything else is an invalid run (exit 6).
Every other kind is evaluated by the KINDS of the module that adds it; a key without an evaluator fails (no evaluator for its kind).
Expectation: a `pending` key is asserted to FAIL in --expect red (a pending key that passes is an unexpected green) and can never be
green; an active key must pass.  `--expect green` additionally requires every key active.

exit codes:
  0  expected state confirmed (red: pending keys fail and active keys pass; green: every key active and passing)
  1  unexpected result
  2  usage error (also a registry error, a missing renderer, a non-empty key folder)
  3  a negative control does not fail its gate (non-discriminating fixture)
  4  GPU busy: the lock is held or another GPU job runs (with --wait-lock only when a GPU job starts between two keys)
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
if __name__ == "__main__":
    # closure a7 (WP CSM): run as a script this file is `__main__`, and every key module or checker that does `import f16_check` (f16_clip_check.py,
    # f16_keys/*.py) would execute it a second time under that name, with its own RegistryError / CaptureFailed classes: an evaluator's
    # `f16_clip_check.CaptureFailed` was then not the class `main()` and `evaluate_key` catch, and ended as an internal error (exit 5) instead of
    # exit 6.  One module object under both names: the exceptions are the same classes everywhere.  (The test is a subprocess:
    # tools/test_f16_check.py `Script`.)
    sys.modules.setdefault("f16_check", sys.modules[__name__])  # f16-check-script-alias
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
OPTIONAL_FIELDS = ("needs", "own_capture", "order", "extra", "rig", "script", "ctest", "self_check", "preset_dependent", "omit", "folder_extra",
                   "async", "async_why")  # ticket 17 (brief 17b): folder_extra; closure attempt 7 (WP EXCL, decision D1): async / async_why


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
    if "omit" in spec:
        omit = spec["omit"]
        if not isinstance(omit, list) or not all(isinstance(o, str) and o.startswith("--") for o in omit):
            raise RegistryError(f"{where}: omit must be a list of option names that start with --")
    if "folder_extra" in spec:  # ticket 17 (brief 17b): option tokens, each value token a relative path inside the capture folder
        folder_extra = spec["folder_extra"]
        if not isinstance(folder_extra, list) or not all(isinstance(t, str) for t in folder_extra):
            raise RegistryError(f"{where}: folder_extra must be a list of strings")
        if folder_extra and not folder_extra[0].startswith("--"):
            raise RegistryError(f"{where}: folder_extra must start with an option, not {folder_extra[0]!r}")
        for token in folder_extra:
            if not token.startswith("--") and (not token or token.startswith("/") or ".." in token.split("/")):
                raise RegistryError(f"{where}: folder_extra value {token!r} must be a non-empty relative path without '..'")
    # decision D1 (WP EXCL): a script key whose rig runs without --pipeline-sync by design (an async-readiness rig) says so: under --validate
    # the wrapper then adds no --pipeline-sync and the backend's verdict, whose images depend on compile timing, is set aside (the key is
    # judged on validation only, as the manifest's `async` command steps); only a backend key can be judged that way.
    if ("async" in spec) != ("async_why" in spec):
        raise RegistryError(f"{where}: async: true and async_why (why this rig runs without --pipeline-sync) go together")
    if "async" in spec:
        if spec["async"] is not True:
            raise RegistryError(f"{where}: async must be true")
        if not (isinstance(spec["async_why"], str) and spec["async_why"].strip() and "\n" not in spec["async_why"]):
            raise RegistryError(f"{where}: async_why must be a non-empty single line")
        if spec["kind"] != "script":
            raise RegistryError(f"{where}: only a script key can be async (a capture is always compared to its reference images)")
    # ticket 30 (brief 30b): a ctest key names its test with word characters only (the runner selects it as the regex ^<name>$)
    if spec["kind"] == "ctest" and not (isinstance(spec.get("ctest"), str) and re.fullmatch(r"[A-Za-z0-9_]+", spec["ctest"])):
        raise RegistryError(f"{where}: a ctest key needs `ctest`, the name of one ctest test (letters, digits and '_' only)")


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


FAMILY_FOLDER = "family-apple9"  # closure attempt 7 (WP EXCL): the directory of every --family apple9 key folder inside --out


def key_dir(out, name, suffix=""):
    """The folder of a key's run: `<out>/<name with / : = as _><suffix>`.  A suffix that carries the forced family (`@apple9` from
    variant_suffix) puts it one level down, in `<out>/family-apple9/` (closure attempt 7, WP EXCL): registered keys named
    `<key>@apple9` (e.g. RAS-6 `ras-dispersion@apple9`) own `<out>/<key>@apple9`, which the --family apple9 run of `<key>` into the
    same out took too (battery attempt 4, row 19 exit 2).  Every key of one invocation has the same suffix, so a sibling derived next
    to a folder (`folder.parent / (name + suffix)`, the key modules' rule) stays in that directory, and the leaf names are unchanged."""
    base = pathlib.Path(out)
    if "apple9" in suffix.split("@")[1:]:
        base = base / FAMILY_FOLDER
    return base / (re.sub(r"[/:=]", "_", name) + suffix)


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


def folder_tokens(spec, folder):  # ticket 17 (brief 17b)
    """The `folder_extra` tokens of a key with every value token made the path `<folder>/<value>` (a per-capture directory or file)."""
    return [token if token.startswith("--") else str(pathlib.Path(folder) / token) for token in spec.get("folder_extra", [])]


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
    tokens = [*spec.get("extra", []), *extras, *folder_tokens(spec, folder)]  # ticket 17 (brief 17b): the folder tokens come last
    if tokens:
        command = replace_options(command, tokens)
    for option in spec.get("omit", []):  # the omitted options go with their values, whether or not the key has extras
        if option in command:
            start = command.index(option)
            end = start + 1
            while end < len(command) and not command[end].startswith("--"):
                end += 1
            del command[start:end]
    if family == "apple9":
        command += ["--force-family", "apple9"]
    if variant == "overflow":
        command += OVERFLOW_ARGS
    return command


def variant_suffix(variant=None, signal=None, family=None, validate=False):
    return "".join(f"@{part}" for part in (variant, signal, family, "validate" if validate else None) if part)


# --- the GPU guard and the process runner ------------------------------------------------------------------------------------
# --validate: API + shader validation (tools/visual_check.sh:45, b0-spec section 13 D2); Metal rejects archive lookups under shader
# validation, hence --no-pipeline-archive.  The runner only sets these in the CHILD environment it builds.
VALIDATE_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog",
                "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}
VALIDATE_ARGS = ["--no-pipeline-archive"]


# F16 ticket 12 (battery attempt 3): --debug-oit-burst requests the debug burst pipeline, never archived by design (brief 12), so its
# archive lookup always misses and the INFO line quotes Metal's "Failed with error:", which run_checked's log rule reads as an error.
# That single line is allowed in a capture that requests the burst; any other archive miss still fails the capture.
BURST_ARCHIVE_MISS = (r"\[INFO\] \[[^\]]+\] \S+/src/platform/metal/pipeline_cache\.cpp:\d+: "
                      r"Pipeline archive miss: Transparency burst \(Failed with error: .*\)")


def capture_allowed_error_lines(command):
    return (BURST_ARCHIVE_MISS,) if "--debug-oit-burst" in command else ()


def capture(command, log, timeout, expected=0, env=None):
    """One renderer process through run_checked (tests replace this); `env` is added to the inherited environment."""
    import os
    from run_checked import run_checked
    return run_checked(command, log, expected=expected, timeout=timeout, env=dict(os.environ, **env) if env else None,
                       allowed_error_lines=capture_allowed_error_lines(command))


def forwarded_tokens(family=None, extras=(), validate=False):
    """The renderer arguments --extra, --validate and --family add to every renderer process of a backend key (closure attempt 7,
    WP EXCL): --validate adds VALIDATE_ARGS, as it does to a capture."""
    return [*extras, *(VALIDATE_ARGS if validate else []), *(["--force-family", "apple9"] if family == "apple9" else [])]


# Closure attempt 7 (WP EXCL, decision 2): --validate reaches the backend keys.  The runner gives the backend VALIDATE_ENV in its
# environment, so a backend that strips the validation variables from a renderer process on purpose (the timing and hitch gates,
# tools/f16_activation_gate.py environment, tools/f16_absence.py) keeps doing so; the wrapper of ForwardedBinary then records the
# validation mode of each renderer process and copies its stderr (the validation layers report there, VALIDATE_ENV) to a log the
# runner scans with the shared allowlist (validation_problems).  Decision D1 (2026-12-06): RT processes keep shader validation too
# (the earlier API-layer-only rule for `--rt on` is lifted), and a shader-validated process gets `--pipeline-sync` after
# VALIDATE_ARGS (--no-pipeline-archive) unless the runner sets FORWARD_SYNC_ENV to 0 for an async-readiness key (`async`).
FORWARD_SYNC_ENV = "F16_FORWARD_PIPELINE_SYNC"
VALIDATE_WRAPPER = """#!/bin/zsh -f
args=("$@" {tokens})
mode=none
if [[ ${{MTL_DEBUG_LAYER:-0}} != 0 ]]; then
  mode=api
  if [[ ${{MTL_SHADER_VALIDATION:-0}} != 0 ]]; then
    mode=shader
    [[ ${{F16_FORWARD_PIPELINE_SYNC:-1}} == 1 ]] && args+=(--pipeline-sync)
  fi
fi
print -r -- "$$ $mode" >> {log}
exec {binary} "${{args[@]}}" 2> >(tee -a {logs}/$$.log >&2; : > {logs}/$$.done)
"""
VALIDATE_MODES = ("shader", "api", "none")
STDERR_COPY_WAIT_S = 30  # the tee of a finished renderer writes its last bytes after the backend saw the exit


class ForwardedBinary:
    """--family / --extra for the backend keys (closure attempt 7, WP EXCL; run_script used to drop them, so a --family apple9 run of
    a script key was the native run in an `@apple9` folder).  A backend starts its renderer processes from the binary path it is given
    and finds siblings next to it (particle_resim_cli, the build directory of ctest and of traces), so the stand-in is a temporary
    directory holding a symlink to every entry of the binary's directory and, in place of the binary, an executable wrapper that
    appends `tokens` to every renderer command line (an option keeps its last value, so an --extra option replaces the backend's own
    value as capture_command does) and appends one line per renderer process to a log, so the runner can prove the forward applied.
    `validate` (decision 2): the wrapper is VALIDATE_WRAPPER, whose log line also names the validation mode of the process."""

    def __init__(self, binary, tokens, validate=False):
        import shlex
        import tempfile
        self.binary, self.tokens, self.validate = pathlib.Path(binary), list(tokens), validate
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="f16-forward-"))
        for entry in sorted(self.binary.parent.iterdir()):
            if entry.name != self.binary.name:
                (self.root / entry.name).symlink_to(entry)
        self.log = self.root / ".f16-forward-processes"
        self.logs = self.root / ".f16-forward-stderr"
        self.path = self.root / self.binary.name
        quoted = " ".join(shlex.quote(token) for token in self.tokens)
        if validate:
            self.logs.mkdir()
            self.path.write_text(VALIDATE_WRAPPER.format(tokens=quoted, log=shlex.quote(str(self.log)), logs=shlex.quote(str(self.logs)),
                                                         binary=shlex.quote(str(self.binary))))
        else:
            self.path.write_text("#!/bin/sh\n"
                                 f"printf '%s\\n' \"$$\" >> {shlex.quote(str(self.log))}\n"
                                 f"exec {shlex.quote(str(self.binary))} \"$@\" {quoted}\n")
        self.path.chmod(0o755)

    def processes(self):
        return len(self.log.read_text().splitlines()) if self.log.is_file() else 0

    def modes(self, since=0):
        """{mode: count} of the renderer processes after the first `since` (validate wrappers only)."""
        lines = self.log.read_text().splitlines()[since:] if self.log.is_file() else []
        found = [line.split()[-1] for line in lines]
        return {mode: found.count(mode) for mode in VALIDATE_MODES if mode in found}

    def take_stderr(self, wait_s=STDERR_COPY_WAIT_S):
        """(text, unfinished): the stderr copies of the renderer processes since the last call, in process order, then removed; a copy
        whose tee did not finish within `wait_s` is counted in `unfinished` (and read as it is)."""
        import time
        logs = sorted(self.logs.glob("*.log"), key=lambda path: int(path.stem)) if self.logs.is_dir() else []
        deadline = time.monotonic() + wait_s
        while any(not path.with_suffix(".done").exists() for path in logs) and time.monotonic() < deadline:
            time.sleep(0.1)
        unfinished = sum(not path.with_suffix(".done").exists() for path in logs)
        text = "".join(path.read_text(errors="replace") for path in logs)
        for path in logs:
            path.unlink(missing_ok=True)
            path.with_suffix(".done").unlink(missing_ok=True)
        return text, unfinished

    def close(self):
        import shutil
        shutil.rmtree(self.root, ignore_errors=True)


def family_problems(folder, family, processes):
    """Why a backend run is not a --family run (empty = it is): no renderer process went through the forwarded binary, or a report
    under the key folder whose hardware.effective_capabilities does not say the family (33b1's rule, as capture_problems)."""
    if family != "apple9":
        return []
    problems = [] if processes else ["no renderer process went through the forwarded binary: --family apple9 did not reach the backend"]
    for path in sorted(pathlib.Path(folder).rglob("report.json")):
        try:
            effective = ((json.loads(path.read_text()).get("hardware") or {}).get("effective_capabilities"))
        except (OSError, ValueError, AttributeError):
            effective = None
        if "apple9" not in str(effective or "").lower():
            problems.append(f"{path.relative_to(folder)}: hardware.effective_capabilities is {effective!r}, expected apple9")
    return problems


def run_backend(command, log, timeout, env=None):
    """One backend process (a `script` or `ctest` key); returns its exit status (tests replace this).  `env` is added to the inherited
    environment (VALIDATE_ENV under --validate; the runner passes it only then).

    The backend leads its own process group and a timeout kills the whole group before the GPU lock is released: a
    script key is `zsh` exec'ing `uv`, whose python child starts the renderer processes, so killing only the direct
    child left an orphan starting GPU processes after the lock was gone (review of brief 38c1, 2026-11-27)."""
    import os
    import signal
    with pathlib.Path(log).open("wb") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=dict(os.environ, **env) if env else None)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()
            process.wait()
            raise CaptureFailed(f"backend timeout after {timeout} s (process group killed): {' '.join(map(str, command))}")


PIPELINES_FALLBACK_DRAWS = re.compile(r"PIPELINES .*?fallbacks \d+ \(draws (\d+)\)")


def fallback_draws(log_text):
    """Fallback draws of the LAST pipeline summary line of a capture log (None when the log has none)."""
    found = PIPELINES_FALLBACK_DRAWS.findall(log_text)
    return int(found[-1]) if found else None


def _command_count(command, option):
    """The non-negative integer value of `option` in a command, or None when absent or not a count."""
    if option in command:
        at = command.index(option) + 1
        if at < len(command) and str(command[at]).isdigit():
            return int(command[at])
    return None


def capture_frame_measured(command):
    """True when the capture frame (--capture-linear-frame) is not before the warm-up (--warmup, default 0): the report's
    `pipelines.measured` counters, which start after the warm-up, then cover the captured frame."""
    capture = _command_count(command, "--capture-linear-frame")
    return capture is not None and capture >= (_command_count(command, "--warmup") or 0)


CAPTURE_FRAME_OPTIONS = (("--capture-linear", "--capture-linear-frame"), ("--export-reference", "--export-reference-frame"))
SEQUENCE_CAPTURE_OPTIONS = ("--capture-linear-sequence", "--capture-sequence")
PARTICLE_CHECK_OPTIONS = ("--debug-particles", "--debug-particles-dump")


def first_judged_frame(command, report=None):
    """The first frame whose output a run's evidence holds (closure attempt 7, WP EXCL, task 2: the late / async-compile rule judges
    the captured frames): the frame of every --capture-linear (minus its --capture-linear-accumulate window) and --export-reference
    capture (default 0, the engine's default), 0 for a capture sequence, and with --debug-particles / --debug-particles-dump the report's
    `particles.first_step_frame` (the checks and dumps start at the first step; the depth collision reads the frame's depth), 0 when the
    report lacks it.  A command that names none of them is judged on every frame (0)."""
    frames = []
    for path_option, frame_option in CAPTURE_FRAME_OPTIONS:
        if path_option in command or frame_option in command:
            frame = _command_count(command, frame_option) if frame_option in command else 0
            if frame is not None and path_option == "--capture-linear":
                accumulate = _command_count(command, "--capture-linear-accumulate")
                if accumulate:
                    frame = max(0, frame + 1 - accumulate)
            frames.append(0 if frame is None else frame)
    if any(option in command for option in SEQUENCE_CAPTURE_OPTIONS):
        frames.append(0)
    if any(option in command for option in PARTICLE_CHECK_OPTIONS):
        first = ((report or {}).get("particles") or {}).get("first_step_frame")
        frames.append(first if type(first) is int and first >= 0 else 0)
    return min(frames) if frames else 0


def capture_window_measured(command, report=None):
    """True when the report's measured window (the frames from --warmup on, `pipelines.measured`) holds every judged frame
    (first_judged_frame).  Closure attempt 7 (WP EXCL, task 2) replaces the WP STEPS branch (a capture inside the warm-up of a command
    without --pipeline-sync judged on the measured window): that branch left the captured frame itself unjudged, and the engine waits
    for the final pipelines only before a --capture frame and a linear capture of signal >= 6 (src/app/engine.cpp, waitAllFinal), not
    before an hdr linear capture, so a fallback draw in a captured frame inside the warm-up passed it."""
    return first_judged_frame(command, report) >= (_command_count(command, "--warmup") or 0)


def process_fallback_draws(log_text, report, command=()):
    """The fallback draws that can reach the evidence of one renderer process (closure attempt 7, WP EXCL, task 2): with the report's
    `pipelines.lastFallbackFrame` (the frame of the last fallback draw, src/pipeline/pipeline_registry.h) none when it lies before the
    judged start, else the measured window when it holds every judged frame, else the start-up total (captured_fallback_draws).  The
    judged start is the first judged frame (first_judged_frame) or the warm-up, whichever comes first: a frame before a captured one can
    reach it through history, and no command is judged on fewer frames than by the measured window it was judged on before.  Without a
    command (a canned result) the start-up total, as before."""
    if not command:
        return fallback_draws(log_text)
    warmup = _command_count(command, "--warmup") or 0
    first = first_judged_frame(command, report)
    return captured_fallback_draws(log_text, report, first >= warmup, first_frame=min(first, warmup))


def captured_fallback_draws(log_text, report, measured_capture, first_frame=None):
    """Fallback draws that can reach the captured image (battery attempt 4, 2026-12-04).  The PIPELINES summary line counts from
    start-up: a key that omits --pipeline-sync draws its first frame with the generic forward pipeline while the specialised variants
    are published (F3, image-identical by design), so that total condemned every late / async-compile capture although the frames
    it judges drew none.  `first_frame` (closure attempt 7, WP EXCL): the first judged frame; when the report carries
    `pipelines.lastFallbackFrame` and its `fallbackDraws` equals the log total, the count is 0 when no draw used a fallback or the last
    one lies before `first_frame`, else that total (a fallback draw in a judged frame).  Otherwise, when the judged frames lie in the
    measured window (`measured_capture`), the report's `pipelines.measured.fallbackDraws`; otherwise, or when the report lacks it, the
    start-up total as before."""
    pipelines = (report or {}).get("pipelines") or {}
    if first_frame is not None and "lastFallbackFrame" in pipelines:
        total, last = pipelines.get("fallbackDraws"), pipelines.get("lastFallbackFrame")
        if type(total) is int and total >= 0 and total == fallback_draws(log_text):
            if total == 0 or (type(last) is int and 0 <= last < first_frame):
                return 0
            return total
    if measured_capture:
        measured = (pipelines.get("measured") or {}).get("fallbackDraws")
        if type(measured) is int and measured >= 0:
            return measured
    return fallback_draws(log_text)


def read_report(folder):
    path = pathlib.Path(folder) / "report.json"
    return json.loads(path.read_text()) if path.is_file() else None


def order_shortfall_problems(report, required=False):
    """F16 closure (OIT5, second review: guard = detection, bound proven): the frames whose transparent ordered pairs exceeded the order
    ICB's commands (`transparency.order_shortfall_frames`, src/diagnostics/bench_report.cpp) must be 0 -- the CPU bound is proven >= the
    pairs, so a nonzero count is a broken proof (or the ocount control) and the image is not the engine's.  `required`: the report must
    carry the key -- a report without a `transparency` object fails too (third review item 4; the engine writes the object in every
    report, src/diagnostics/f16_report_state.cpp).  Not required: older fixtures of other tools may lack it."""
    transparency = (report or {}).get("transparency")
    if not isinstance(transparency, dict):
        return ["transparency.order_shortfall_frames is missing (the report has no transparency object)"] if required else []
    if "order_shortfall_frames" not in transparency:
        return ["transparency.order_shortfall_frames is missing"] if required else []
    count = transparency["order_shortfall_frames"]
    if type(count) is not int or count != 0:
        return [f"transparency.order_shortfall_frames is {count!r} (first frame {transparency.get('order_shortfall_first_frame')!r}), "
                f"expected 0: the transparent order ICB was short of the ordered pairs (guard = detection, bound proven)"]
    return []


# The commit that added `transparency.order_shortfall_frames` to the report (OIT5 second review, src/diagnostics/bench_report.cpp).
ORDER_SHORTFALL_COMMIT = "41b9ab6fea07ed8a380b5a54e95a154779c68914"


def binary_reports_order_shortfall(binary):
    """Whether the tree that built `binary` can write `transparency.order_shortfall_frames` (closure attempt 7b, 18.13a.a1): False only
    when the nearest enclosing git checkout of the binary provably does not contain ORDER_SHORTFALL_COMMIT (`git merge-base
    --is-ancestor` exit 1: a battery marker tree built before OIT5, which has no order ICB to be short of).  Anything else -- the commit
    is an ancestor, no checkout, an unknown object, a git error -- keeps the key required (strict)."""
    for folder in pathlib.Path(binary).parents:
        if (folder / ".git").exists():
            try:
                result = subprocess.run(["git", "-C", str(folder), "merge-base", "--is-ancestor", ORDER_SHORTFALL_COMMIT, "HEAD"],
                                        stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                return True
            return result.returncode != 1
    return True


def reported_overflow_frames(report):
    """`meshlets.overflow_frames` of a report as a count (0 when absent or not an integer)."""
    count = ((report or {}).get("meshlets") or {}).get("overflow_frames")
    return count if type(count) is int else 0


def overflow_problems(returncode, log_text, report, frames=FRAMES):
    """Why a `--variant overflow` run is NOT a valid forced-overflow capture (empty list = valid)."""
    problems = order_shortfall_problems(report)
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
    # The expected exit 1 must not hide a crash or a driver error: the error scan of run_checked does not run for it.
    for line in log_text.splitlines():
        if not line.startswith("MESHLETS") and OVERFLOW_ERROR_SCAN.search(line):
            problems.append(f"error line in a forced-overflow log: {line.strip()[:120]}")
            break
    return problems


OVERFLOW_ERROR_SCAN = re.compile(r"GPU timeout|command buffers failed|Metal Validation Error|GPU feedback failure|\[ERROR\]")


def validation_problems(folder, variant, text=None):
    """Messages of the shared Metal log allowlist (tools/f16_collect.py collect_metal); under --variant overflow the meshlet check's own
    lines and its expected `EXIT 1` are not messages.  Battery attempt 4 (2026-12-04): the F16 self-check PASS lines and the warning of
    --debug-transparency-corrupt overflow-opaque joined the shared allowlist (row 22 stopped at them).  `text`: the log to scan in place
    of `folder`/engine.log (a backend key's renderer stderr, ForwardedBinary.take_stderr)."""
    import f16_collect
    log = pathlib.Path(folder) / "engine.log"
    if text is None:
        text = log.read_text(errors="replace") if log.is_file() else ""
    lines = text.splitlines()
    if variant == "overflow":
        lines = [line for line in lines if not line.startswith("MESHLETS") and line != "EXIT 1"]
    filtered = pathlib.Path(folder) / "validate-log.txt"
    filtered.write_text("\n".join(lines) + "\n")
    found = f16_collect.collect_metal(folder, {"log_path": str(filtered)})
    if not found:
        return []
    return [f"{found['unmatched_count']} Metal validation or unexpected log message(s), first: {found['unmatched_sample'][0][:120]}"]


def command_frames(command):
    """The `--frames` value of a capture command (FRAMES when it has none)."""
    if "--frames" in command:
        at = command.index("--frames") + 1
        if at < len(command) and command[at].isdigit():
            return int(command[at])
    return FRAMES


def capture_problems(name, spec, folder, status, variant=None, family=None, validate=False, frames=FRAMES, measured_capture=False,
                     command=(), order_shortfall=True):
    """Process-level evidence of one capture: exit, fallback draws, forced overflow, bench-scene presence, effective family.
    `frames`: the `--frames` of the command (the forced-overflow check compares `meshlets.overflow_frames` to it);
    `command` (closure attempt 7, WP EXCL): the capture command, whose judged frames decide the fallback draws (process_fallback_draws);
    without it `measured_capture` (the capture frame is not before the warm-up), see captured_fallback_draws.
    `order_shortfall` False (binary_reports_order_shortfall: a binary built before the key existed): the key is not required; a value
    the report does carry is still judged."""
    folder = pathlib.Path(folder)
    log = folder / "engine.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    problems = []
    report = read_report(folder)
    # F16 closure (OIT5, third review item 4): the shortfall key is required in every capture whose report shows an overflow frame
    # (the order ICB ran), not only in --variant overflow.
    required = order_shortfall and (variant == "overflow" or reported_overflow_frames(report) > 0)
    if variant == "overflow":
        problems += overflow_problems(status.get("returncode"), text, report, frames=frames)
        problems += [p for p in order_shortfall_problems(report, required=required) if p not in problems]
    else:
        problems += order_shortfall_problems(report, required=required)
        if not status.get("passed"):
            problems.append(f"capture failed: {status.get('failures')}")
    draws = process_fallback_draws(text, report, command) if command else captured_fallback_draws(text, report, measured_capture)
    if draws is None or draws > 0:
        problems.append(f"capture served fallback pipelines (fallback draws {draws}); its image is not the engine's")
    if family == "apple9" and "apple9" not in str(((report or {}).get("hardware") or {}).get("effective_capabilities", "")).lower():
        problems.append("hardware.effective_capabilities is not apple9")
    scene = spec["scene"] or ""
    if report is not None and (scene.split("/")[0] == "oit-backdrop" or "bg=1" in scene.split("/")[1:]):
        if ((report.get("transparency") or {}).get("pass_present")) is not False:
            problems.append("report.transparency.pass_present must be false for a scene without blended surfaces")
    if validate:
        problems += validation_problems(folder, variant)
    return problems


def suffix_collision(registry, name, suffix):
    """The note of a usage error whose folder is ALSO the plain folder of another registered key (battery attempt 4, 2026-12-04:
    ras-dispersion under --family apple9 and the registered RAS-6 key ras-dispersion@apple9 share {out}/ras-dispersion@apple9, so a
    --family run into the --out of the plain run cannot capture it; closure attempt 7 moved the family folders to `<out>/family-apple9/`,
    key_dir, so that case is gone); empty when there is no such key."""
    if not suffix:
        return ""
    folder = key_dir("", name, suffix)
    other = next((m for m in sorted(registry.keys) if m != name and key_dir("", m) == folder), None)
    return (f" (suffix collision: {name} with {suffix} has the folder of the registered key {other}; exclude it from this invocation "
            f"or use another --out)") if other else ""


def run_captures(registry, names, args, out, binary, suffix):
    """Serial captures and backends under the lock; the GPU guard runs before EVERY process."""
    variant, family, validate = args.variant, args.family, args.validate
    env = VALIDATE_ENV if validate else None
    extras = [*args.extra, *(VALIDATE_ARGS if validate else [])]

    def backend_job(n):
        spec = registry.keys[n]
        return key_state(registry, n) == "active" and (spec["kind"] in ("script", "ctest") or bool(spec.get("self_check")))

    jobs = [n for n in names if has_capture(registry.keys[n]) or backend_job(n)]
    for n in jobs:  # before anything starts: a stale folder is a usage error
        folder = key_dir(out, n, suffix)
        if folder.exists() and any(folder.iterdir()):
            raise RegistryError(f"{folder} is not empty: choose a new --out{suffix_collision(registry, n, suffix)}")

    # closure attempt 7 (WP EXCL): what the backend keys get of --family / --extra / --validate
    tokens = forwarded_tokens(family, args.extra, validate)
    scripts = any(registry.keys[n]["kind"] == "script" for n in jobs)
    forward = ForwardedBinary(binary, tokens, validate) if tokens and scripts else None
    order_shortfall = binary_reports_order_shortfall(binary)
    try:
        with gpu_lock.hold(blocking=bool(getattr(args, "wait_lock", False))):
            for n in jobs:
                busy = gpu_lock.running_gpu_processes()
                if busy:
                    raise GpuBusy(f"refusing to start {n}: other GPU jobs are running: {', '.join(busy)}")
                spec, folder = registry.keys[n], key_dir(out, n, suffix)
                folder.mkdir(parents=True, exist_ok=True)
                if spec["kind"] == "script":
                    run_script(spec, n, folder, binary, args.timeout, forward, family, env,
                               metalfx_defect=bool(getattr(args, "metalfx_defect_allowlist", False)))
                    continue
                if spec["kind"] == "ctest":
                    run_ctest(spec, n, folder, binary, args.timeout)
                    continue
                if spec.get("self_check"):
                    run_self_check(spec, n, folder, binary, args.timeout, env, tokens, family, validate)
                    continue
                command = capture_command(binary, spec, folder, variant, args.signal, family, extras)
                status = capture(command, folder / "engine.log", args.timeout, 1 if variant == "overflow" else 0, env)
                problems = capture_problems(n, spec, folder, status, variant, family, validate, frames=command_frames(command),
                                            command=command, order_shortfall=order_shortfall)
                if problems:
                    raise CaptureFailed(f"{n}: {'; '.join(problems)}")
    finally:
        if forward is not None:
            forward.close()


def script_rig(name, spec):
    """The rig a script key passes to its backend: `/rig=NAME` of the key name, else the key's own `rig`."""
    match = re.search(r"/rig=([^/]+)", name)
    return match.group(1) if match else spec.get("rig")


def backend_validation_problems(folder, modes, text, unfinished, metalfx_defect=None):
    """Why the gate run of a backend key is not a clean --validate run (empty = it is), decision 2: no renderer process went through
    the wrapper, every renderer process ran without the validation layers (its backend strips them: a timing or hitch gate, never a
    validated run), a stderr copy did not finish, or a message outside the shared allowlist (validation_problems)."""
    problems = []
    if not modes:
        problems.append("no renderer process went through the forwarded binary: --validate did not reach the backend")
    elif set(modes) == {"none"}:
        problems.append(f"every renderer process ran without the validation layers (modes {modes}): the backend strips them")
    if unfinished:
        problems.append(f"{unfinished} renderer stderr copy(ies) did not finish")
    if metalfx_defect is not None:   # --metalfx-defect-allowlist: `metalfx_defect` receives the counts (a dict, filled in place)
        version = metalfx_framework_version()
        metalfx_defect["metalfx_version"] = version
        if version in METALFX_VERIFIED_VERSIONS:
            text, counts = metalfx_defect_filter(text)
            metalfx_defect["counts"] = counts
        else:   # review 4: the defect is characterised on these versions only; elsewhere every message counts
            problems.append(f"unverified MetalFX version {version}: --metalfx-defect-allowlist applies to MetalFX "
                            f"{', '.join(METALFX_VERIFIED_VERSIONS)} only")
    return problems + validation_problems(folder, None, text)


# WP EXCL decision 1 (orchestrator, 2026-12-07): the MetalFX temporal denoised scaler under shader validation, a framework defect
# scoped to ONE step (closure fragment EXCL, `EXCL.denoised-validate`: --metalfx-defect-allowlist, refused for any other key or without
# --validate).  Each renderer process of reactive-pane-denoised@validate logged, on the device (MetalFX 41.1, macOS 27.3, M5 Max): 11
# shader-validation "Invalid load ... at offset 12672" reports in MetalFX's Conv3x3Stride1U8 kernel on a 12672-byte buffer that MetalFX
# allocates itself (-[Conv3x3Stride1 createBuffers] from -[UBFNet setupModelWithLibrary:]), 33 API-layer "Redundant call to
# setComputePipelineState" warnings logged inside MetalFX's encode call, and MetalFX's own two "[MetalFX] UBFNet / dBFNet fused-MXU path
# ACTIVE" lines.  The engine passes nothing that sizes that buffer.  Only these three forms, each with its MetalFX identifiers, are
# removed: the warning only between the engine's METALFX-ENCODE begin/end markers of the same thread (PHOSPHOR_METALFX_ENCODE_MARKERS,
# src/platform/metal/metalfx_denoise.cpp of 930df4ce, the last revision with the scaler: the API layer names no encoder in it), the
# invalid load only with its function and its MetalFX allocation stack.  Every other line goes to the shared allowlist unchanged.
# Review 4 (2026-12-07): only on the MetalFX versions
# metalfx_lifetime verifies (VerifiedFrameworkVersions, src/platform/metal/metalfx_lifetime.cpp), only the observed 12672-byte buffer read
# at offset 12672, and the encode brackets are tracked per thread (interleaved brackets of two threads are not an error).
METALFX_DEFECT_KEYS = ("reactive-pane-denoised",)
METALFX_VERIFIED_VERSIONS = ("40.9", "41.1")
METALFX_MARKERS_ENV = {"PHOSPHOR_METALFX_ENCODE_MARKERS": "1"}
METALFX_BUNDLE_PLIST = pathlib.Path("/System/Library/Frameworks/MetalFX.framework/Resources/Info.plist")
_NSLOG = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ [^\[\s]+\[(\d+):(\d+)\] (.*)$")
_ENCODE_MARK = re.compile(r"^METALFX-ENCODE (begin|end) denoised thread (\d+)$")
_SEPARATOR = "=" * 65
_INVALID_LOAD = re.compile(r"^Invalid Metal usage: Invalid load in 'device' or 'constant' address space at offset 12672, executing compute "
                           r'function: "Conv3x3Stride1U8" ?$')
_INVALID_BUFFER = re.compile(r"^MTLBuffer: <no label>, length:12672, ")
_ALLOCATED_BY = (re.compile(r"^\d+\s+MetalFX\s+0x[0-9a-f]+ -\[Conv3x3Stride1 createBuffers\] \+ \d+$"),
                 re.compile(r"^\d+\s+MetalFX\s+0x[0-9a-f]+ -\[UBFNet setupModelWithLibrary:\] \+ \d+$"))
_REDUNDANT = ("Compute Command Encoder Set Compute Pipeline State Validation", "Redundant call to setComputePipelineState.")
_METALFX_INFO = re.compile(r"^\[MetalFX\] (UBFNet|dBFNet) fused-MXU path ACTIVE \(Metal4; NHWC-native\)$")


def metalfx_framework_version(plist=METALFX_BUNDLE_PLIST):
    """CFBundleVersion of /System/Library/Frameworks/MetalFX.framework, the key metalfx_lifetime reads (loadedFrameworkVersion)."""
    import plistlib
    try:
        with open(plist, "rb") as handle:
            return str(plistlib.load(handle).get("CFBundleVersion") or "unknown")
    except (OSError, ValueError, plistlib.InvalidFileException):
        return "unknown"


def metalfx_defect_filter(text):
    """(the text without the three MetalFX forms above, counts): `counts` has per process (the pid of the latest NSLog line) the invalid
    loads, the redundant-pipeline warnings and the MetalFX info lines removed, and the encode brackets seen.  A form missing any of its
    identifiers stays in the text, as do unbalanced markers (per thread: `open` holds the threads inside a bracket)."""
    lines = text.splitlines()
    kept, counts, pid, open_threads, i = [], {}, None, set(), 0

    def bump(field):
        entry = counts.setdefault(pid or "unknown", {"invalid_load_conv3x3stride1u8": 0, "redundant_set_compute_pipeline_state": 0,
                                                     "metalfx_info": 0, "encode_brackets": 0})
        entry[field] += 1

    while i < len(lines):
        line = lines[i]
        nslog = _NSLOG.match(line)
        if nslog:
            pid = nslog.group(1)
        mark = _ENCODE_MARK.match(line)
        if mark:
            thread = mark.group(2)
            if mark.group(1) == "begin" and thread not in open_threads:
                open_threads.add(thread)
                i += 1
                continue
            if mark.group(1) == "end" and thread in open_threads:
                open_threads.discard(thread)
                bump("encode_brackets")
                i += 1
                continue
            kept.append(line)   # an unbalanced or foreign marker is a message
            i += 1
            continue
        if nslog and _METALFX_INFO.match(nslog.group(3)):
            bump("metalfx_info")
            i += 1
            continue
        if (nslog and nslog.group(3) == _REDUNDANT[0] and i + 1 < len(lines) and lines[i + 1] == _REDUNDANT[1]
                and nslog.group(2) in open_threads):
            bump("redundant_set_compute_pipeline_state")
            i += 2
            continue
        if line == _SEPARATOR and i + 1 < len(lines) and _INVALID_LOAD.match(lines[i + 1]):
            end = next((j for j in range(i + 2, len(lines)) if lines[j] == _SEPARATOR), None)
            block = lines[i + 1:end] if end is not None else []
            tail = block[next((k for k, b in enumerate(block) if b.strip() == "MTLBuffer allocated here:"), len(block)):]
            if (end is not None and any(_INVALID_BUFFER.match(b) for b in block)
                    and all(any(rule.match(b.strip()) for b in tail) for rule in _ALLOCATED_BY)):
                bump("invalid_load_conv3x3stride1u8")
                i = end + 1
                continue
        kept.append(line)
        i += 1
    kept += [f"METALFX-ENCODE begin denoised thread {thread} without its end" for thread in sorted(open_threads)]
    return "\n".join(kept) + ("\n" if kept else ""), counts


def run_script(spec, name, folder, binary, timeout, forward=None, family=None, env=None, metalfx_defect=False):
    """`zsh <script> <binary> <folder> <rig> [--control NAME]`: the gate run, then one run per control (which must fail).  With
    --family / --extra / --validate the backend is given the ForwardedBinary's wrapper instead of the binary (closure attempt 7,
    WP EXCL); the renderer processes it started and the forwarded tokens are recorded in script-result.json, and under --family
    apple9 a run in which no renderer process went through the wrapper, or a report that is not effective apple9, is invalid
    (family_problems).  Under --validate (`env` = VALIDATE_ENV, decision 2) every backend run gets `env`, the validation modes of
    the renderer processes are recorded, and the gate run must be a clean validated run (backend_validation_problems); a control
    run's messages are counted in script-result.json (a control is meant to fail its gate, not to be judged)."""
    rig = script_rig(name, spec)
    if not spec.get("script") or not rig:
        raise RegistryError(f"script key {name!r} has no script or no rig (set `rig` or name it `{name}/rig=NAME`)")
    script = str(REPO / spec["script"])
    given = str(forward.path) if forward is not None else str(binary)
    before = forward.processes() if forward is not None else 0
    validating = forward is not None and forward.validate
    asynchronous = validating and spec.get("async") is True   # decision D1: an async-readiness rig, judged on validation only
    backend_env = {"env": {**env, FORWARD_SYNC_ENV: "0" if asynchronous else "1", **(METALFX_MARKERS_ENV if metalfx_defect else {})}} \
        if validating and env else {}
    if validating:
        forward.take_stderr(wait_s=0)  # nothing left from an earlier key
    result = {"exit": run_backend(["zsh", script, given, str(folder), rig], folder / "backend.log", timeout, **backend_env), "controls": {}}
    validation = []
    if validating:
        modes = forward.modes(before)
        text, unfinished = forward.take_stderr()
        defect = {} if metalfx_defect else None
        validation = backend_validation_problems(folder, modes, text, unfinished, defect)
        result["validation"] = {"modes": modes, "problems": validation, "controls": {}, **({"metalfx_defect": defect} if metalfx_defect else {})}
    if result["exit"] not in (0, 1):
        raise CaptureFailed(f"{name}: backend exit {result['exit']} is an invalid run")
    if result["exit"] == 0:  # `summary.json` is the summary the script writes in the directory it is given
        try:
            json.loads((folder / "summary.json").read_text())
        except (OSError, ValueError) as error:
            raise CaptureFailed(f"{name}: backend exit 0 without a readable summary.json ({error}): an invalid run") from error
    for control in spec["controls"]:
        control_dir = folder / f"control-{control}"
        control_dir.mkdir(parents=True, exist_ok=True)
        start = forward.processes() if validating else 0
        code = run_backend(["zsh", script, given, str(control_dir), rig, "--control", control], control_dir / "backend.log", timeout,
                           **backend_env)
        if validating:
            text, _ = forward.take_stderr()
            defect = {}
            if metalfx_defect:
                text, counts = metalfx_defect_filter(text)
                defect = {"metalfx_defect": {"counts": counts}}
            result["validation"]["controls"][control] = {"modes": forward.modes(start), "messages": len(validation_problems(control_dir, None, text)),
                                                         **defect}
        if code not in (0, 1):
            raise CaptureFailed(f"{name}: backend control {control} exit {code} is an invalid run")
        result["controls"][control] = code
    if forward is not None:
        result["forward"] = {"tokens": forward.tokens, "renderer_processes": forward.processes() - before}
    if asynchronous:
        result["judged"] = "validation-only"   # eval_backend: the backend's own verdict and the controls' are recorded, not judged
    (folder / "script-result.json").write_text(json.dumps(result, indent=2) + "\n")
    problems = family_problems(folder, family, result["forward"]["renderer_processes"]) if forward is not None else []
    problems += validation
    if problems:
        raise CaptureFailed(f"{name}: {'; '.join(problems)}")


def self_check_outcome(code, text, line):
    """0 = gate met (exit 0 and a `| PASS` line with the prefix), 1 = gate failed (exit 1 and its `| FAIL` line), None = invalid."""
    prefix = "^" + re.escape(line) + r".*\| "
    if code == 0 and re.search(prefix + "PASS", text, re.M):
        return 0
    if code == 1 and re.search(prefix + "FAIL", text, re.M):
        return 1
    return None


VALIDATE_API_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog"}  # row 22's API-only form (f16_battery f16_run_parts)


def runs_rt(command):
    """The last `--rt` of a renderer command line is `on` (an RT kernel runs; f16_battery rt_capture's rule)."""
    indexes = [i for i, word in enumerate(command) if word == "--rt"]
    return bool(indexes) and indexes[-1] + 1 < len(command) and command[indexes[-1] + 1] == "on"


def validation_env(command):
    """The --validate environment of one renderer command: API + shader validation, RT kernels included (decision D1, 2026-12-06: the
    earlier API-layer-only rule for a command that runs an RT kernel is lifted)."""
    return VALIDATE_ENV


def validation_command(command):
    """Decision D1: a shader-validated renderer command carries --pipeline-sync (and VALIDATE_ARGS, which the tokens already add)."""
    return command if "--pipeline-sync" in command else [*command, "--pipeline-sync"]


def run_self_check(spec, name, folder, binary, timeout, env=None, tokens=(), family=None, validate=False):
    """The engine run named by the key (no linear capture): the gate run, then one run per control with its extra arguments (it must
    FAIL).  `self_check` = {"args": [...], "line": "<prefix of the PASS/FAIL line>", "control_args": {control: [...]}}.  The
    --family / --extra / --validate tokens (forwarded_tokens) end every command line (closure attempt 7, WP EXCL).  Under --validate
    (decision 2, refined by D1) every command runs under API + shader validation with --pipeline-sync (validation_env,
    validation_command), and the gate run's log must hold no message outside the shared allowlist (validation_problems)."""
    check = spec["self_check"]
    if not check.get("args") or not check.get("line"):
        raise RegistryError(f"self-check key {name!r} needs self_check args and line")
    result = {"exit": None, "controls": {}}
    runs = [(None, folder, [])] + [(c, folder / f"control-{c}", check.get("control_args", {}).get(c)) for c in spec["controls"]]
    validation = []
    for control, directory, extra in runs:
        if extra is None:
            raise RegistryError(f"self-check key {name!r} has no control_args for control {control!r}")
        directory.mkdir(parents=True, exist_ok=True)
        command = [str(binary), *check["args"], *extra, *tokens]
        command = validation_command(command) if validate else command
        status = capture(command, directory / "engine.log", timeout, 0, validation_env(command) if validate else env)
        text = (directory / "engine.log").read_text(errors="replace")
        if validate and control is None:
            validation = validation_problems(directory, None)
        outcome = self_check_outcome(status.get("returncode"), text, check["line"])
        if outcome is None:
            raise CaptureFailed(f"{name}: {'control ' + control if control else 'gate'} run is invalid (exit {status.get('returncode')}, "
                                f"no `{check['line']} ... | PASS|FAIL` line to match)")
        if control is None:
            result["exit"] = outcome
        else:
            result["controls"][control] = outcome
    (folder / "script-result.json").write_text(json.dumps(result, indent=2) + "\n")
    problems = family_problems(folder, family, len(runs)) + validation
    if problems:
        raise CaptureFailed(f"{name}: {'; '.join(problems)}")


# ticket 30 (brief 30b): the control runs of a ctest key and the validity of every ctest run
CTEST_CONTROL_ENV = "PHOSPHOR_F16_CONTROL"


def ctest_outcome(junit, test, code):
    """0 = the CTest junit file holds exactly one test case, named `test`, with status "run" and no <failure>, and ctest exited 0;
    1 = that test FAILED as stated: status "fail" with exactly one <failure> child whose message is "Failed" (CTest's text for a
    non-zero exit or a missing PASS_REGULAR_EXPRESSION), and ctest exited non-zero; None = an invalid run: no readable junit, no or
    several test cases, another name, a skipped test, a test unable to start ("notrun"), a timeout or a crash (CTest writes its status
    text in the message: "Timeout", "SEGFAULT", "BAD_COMMAND", ...), or an exit status that contradicts the junit.  As every backend of
    this runner (run_script: exit 0 / 1 else invalid; self_check_outcome), only a stated failure fails a gate.  The junit form is
    CTest's `--output-junit`, read the same way by tools/f16_ticket_ready.py `junit_outcome`."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(junit).getroot()
    except (OSError, ET.ParseError):
        return None
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    cases = suite.findall("testcase") if suite is not None else []
    if len(cases) != 1 or cases[0].get("name") != test:
        return None
    status, children = cases[0].get("status"), list(cases[0])
    if any(child.tag in ("skipped", "error") for child in children):
        return None
    failures = [child for child in children if child.tag == "failure"]
    if status == "run" and not failures and code == 0:
        return 0
    if status == "fail" and len(failures) == 1 and failures[0].get("message") == "Failed" and code != 0:
        return 1
    return None


def run_ctest(spec, name, folder, binary, timeout):
    """The gate run of a ctest key without CTEST_CONTROL_ENV, then one run per control with CTEST_CONTROL_ENV=<control> in
    `<folder>/control-<control>` (the test reads the variable and must FAIL): `ctest --test-dir <binary's directory> -R ^<ctest>$
    --output-on-failure --output-junit <dir>/ctest.xml` through `env`, so run_backend keeps its signature.  Records the outcome of each
    run (0 met / 1 failed, `ctest_outcome`) in script-result.json, as run_script does; an invalid run raises CaptureFailed."""
    if not spec.get("ctest"):
        raise RegistryError(f"ctest key {name!r} has no `ctest` test name")
    folder = pathlib.Path(folder)
    result = {"exit": None, "controls": {}}
    for control in [None, *spec["controls"]]:
        directory = folder if control is None else folder / f"control-{control}"
        directory.mkdir(parents=True, exist_ok=True)
        environment = ["env", "-u", CTEST_CONTROL_ENV] if control is None else ["env", f"{CTEST_CONTROL_ENV}={control}"]
        junit = directory / "ctest.xml"
        code = run_backend([*environment, "ctest", "--test-dir", str(pathlib.Path(binary).parent), "-R", f"^{spec['ctest']}$",
                            "--output-on-failure", "--output-junit", str(junit)], directory / "ctest.log", timeout)
        outcome = ctest_outcome(junit, spec["ctest"], code)
        if outcome is None:
            which = "gate" if control is None else f"control {control}"
            raise CaptureFailed(f"{name}: {which} ctest run is invalid (ctest exit {code}; {junit} must hold exactly one run of "
                                f"{spec['ctest']})")
        if control is None:
            result["exit"] = outcome
        else:
            result["controls"][control] = outcome
    (folder / "script-result.json").write_text(json.dumps(result, indent=2) + "\n")


# --- evaluation ---------------------------------------------------------------------------------------------------------------
def eval_support(context, name, spec, folder):
    return {"pass": True, "note": "capture valid (functional check only)"}


def eval_backend(context, name, spec, folder):
    """script / ctest: the recorded exit status of the gate run (0 met) and of every control (must be 1)."""
    path = pathlib.Path(folder) / "script-result.json"
    if not path.is_file():
        return {"pass": False, "reason": "no backend result recorded"}
    data = json.loads(path.read_text())
    if data.get("judged") == "validation-only":   # decision D1: an async key under --validate (run_script raised on any validation problem)
        return {"pass": True, "exit": data["exit"], "judged": "validation-only", "controls": {}}
    return {"pass": data["exit"] == 0, "exit": data["exit"],
            "controls": {c: {"fails_gate": code == 1, "exit": code} for c, code in data.get("controls", {}).items()}}


BUILTIN_EVALUATORS = {"support": eval_support, "script": eval_backend, "ctest": eval_backend, "self-check": eval_backend}


def evaluate_key(registry, context, name, folder):
    spec = registry.keys[name]
    evaluator = registry.kinds.get(spec["kind"]) or BUILTIN_EVALUATORS.get(spec["kind"])
    if evaluator is None:
        return {"pass": False, "reason": f"no evaluator for kind {spec['kind']}"}
    try:
        return evaluator(context, name, spec, folder)
    except ValueError as error:
        # battery attempt 4 (2026-12-04): a reference that refuses its input by contract (f16_reference / f16_particles_reference
        # ReferenceRefused, e.g. a jittered camera under --upscaler temporal) gives no result for the key: it fails, with the refusal
        # as its reason, instead of ending the whole invocation as an internal error.  Any other ValueError stays internal.
        if type(error).__name__ != "ReferenceRefused":
            raise
        return {"pass": False, "refused": True, "reason": f"reference refused: {error}"}
    except (RegistryError, CaptureFailed, GpuBusy):
        raise  # `main()` maps these to exit 2 / 6 / 4; the module alias at the top makes them the classes a key module raises when run as a script too
    except RuntimeError as error:
        # closure a7 (WP CSM): an evaluator's "invalid run" (a void precondition, a missing input) is raised as a RuntimeError.  It used to leave
        # this function and end the whole invocation before the later keys were evaluated and before results.json was written (the run of
        # `lit-shadow@csm` listed before `particles-soft` hid the latter's verdict).  It is now the key's own entry; `run` still maps any
        # invalid entry to EXIT_INTERNAL (an invalid run is never a gate result), after every selected key has had its verdict.
        return {"pass": False, "evaluator_error": True, "reason": f"invalid run: {error}"}


def expectation(state, mode, result, gated=True):
    """A pending key is asserted to fail in red mode and is never green; an active key must pass.  A report-only key (`gated` false) and
    a support capture are published, never asserted: they can turn the run neither red nor green."""
    if state == "support" or not gated:
        return {"asserted": False, "met": True}
    if state == "pending":
        return {"asserted": True, "expected_pass": False, "met": (not result["pass"]) and mode == "red"}
    return {"asserted": True, "expected_pass": True, "met": bool(result["pass"])}


def non_discriminating_controls(entries):
    """`key:control` of every control of a gated entry that did not fail its gate (the cause of BLOCKED_NON_DISCRIMINATING_FIXTURE),
    sorted.  On a build patched to restore the defect a control simulates, that control equals the engine by construction: the 46c
    CTRL-* steps pin the exact list (closure attempt 7b, CTRL-27b-f1 / CTRL-29-e1)."""
    return sorted(f"{e.get('key', '?')}:{name}" for e in entries if e.get("gated") for name, c in (e.get("controls") or {}).items()
                  if not c.get("fails_gate", False))


def verdict(entries, mode, gates=None, complete=True):
    """(status, exit code): non-discriminating controls of gated keys first, then the expectations; an unfiltered (`complete`) green
    run additionally needs every gate id and the temporal row of `gates` active."""
    if any(e.get("result", {}).get("evaluator_error") for e in entries):
        return "INVALID_RUN", EXIT_INTERNAL
    if non_discriminating_controls(entries):
        return "BLOCKED_NON_DISCRIMINATING_FIXTURE", EXIT_NON_DISCRIMINATING
    if all(e["expectation"]["met"] for e in entries):
        if mode == "green" and complete and gates is not None and not all(row["active"] for row in gates.values()):
            return "RED", EXIT_UNEXPECTED
        return ("GREEN" if mode == "green" else "EXPECTED_RED_CONFIRMED"), EXIT_OK
    return ("RED" if mode == "green" else "UNEXPECTED_RESULT"), EXIT_UNEXPECTED


def judged_gate_ids(entries):
    """The decision-12 ids that at least one selected gated key stands for."""
    return {e["gate"] for e in entries if e["gate"] in GATE_IDS and e["gated"] and e["state"] != "support"}


def has_result(folder):
    folder = pathlib.Path(folder)
    return (folder / "engine.log").is_file() or (folder / "script-result.json").is_file()


def apple9_comparison(spec, out, name, folder, native_suffix):
    """`--family apple9`: a key that is not preset dependent must give the native capture's bytes (0 ULP); a preset-dependent one
    is compared by its kind (ticket 22 `absence`) and asserts nothing here."""
    if spec.get("preset_dependent", True):
        return {"note": "apple9: baseline comparison is the key kind's (ticket 22 'absence')"}
    native = key_dir(out, name, native_suffix) / "engine.pfm"
    candidate = pathlib.Path(folder) / "engine.pfm"
    equal = native.is_file() and candidate.is_file() and native.read_bytes() == candidate.read_bytes()
    return {"equal": equal, "native": str(native)}


def evaluate(registry, names, out, mode, binary, suffix="", variant=None, family=None, native_suffix=""):
    context = {"out": pathlib.Path(out), "binary": binary, "variant": variant}
    entries = []
    for name in names:
        spec, state = registry.keys[name], key_state(registry, name)
        folder = key_dir(out, name, suffix)
        if state == "pending" and not has_result(folder):  # a pending key is never evaluated without its captures
            result = {"pass": False, "reason": f"pending: ticket {spec['owner']}"}
        else:
            result = evaluate_key(registry, context, name, folder)
        if state == "pending" and result["pass"] is False and "reason" not in result:
            result["reason"] = f"pending: ticket {spec['owner']}"
        if family == "apple9" and has_capture(spec):
            result["apple9"] = apple9_comparison(spec, out, name, folder, native_suffix)
            if result["apple9"].get("equal") is False:
                result["pass"] = False
                result.setdefault("reason", "the apple9 capture differs from the native capture")
        controls = result.pop("controls", {})
        met = {"asserted": True, "met": False} if result.get("evaluator_error") else expectation(state, mode, result, spec["gated"])  # an invalid run meets nothing
        entries.append({"key": name, "gate": spec["gate"], "kind": spec["kind"], "state": state, "owner": spec["owner"],
                        "gated": spec["gated"], "result": result, "controls": controls, "expectation": met})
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
            "extra": list(args.extra), "thresholds": THRESHOLDS, "keys": names,
            **({"metalfx_defect_allowlist": True} if getattr(args, "metalfx_defect_allowlist", False) else {})}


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
    blind = non_discriminating_controls(entries)
    if blind:  # closure attempt 7b: the exact list a patched-build step (46c CTRL-*) can pin, see verdict()
        lines += ["", f"non-discriminating controls: {', '.join(blind)}"]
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
    parser.add_argument("--validate", action="store_true", help="API + shader validation (MTL_* in the child environment, --no-pipeline-archive); "
                                                                "any Metal message makes the capture invalid")
    parser.add_argument("--metalfx-defect-allowlist", action="store_true",
                        help="WP EXCL decision 1: under --validate, for reactive-pane-denoised only, remove the MetalFX denoised scaler's "
                             "framework-defect messages (metalfx_defect_filter) before the shared allowlist")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--wait-lock", action="store_true",
                        help="wait for the shared GPU lock and for running GPU processes before the first capture instead of exiting 4 "
                             "(closure attempt 7, WP EXCL: non-blocking attempts never won the lock against blocking gpu_lock.py waiters)")
    return parser


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.keys_dir)
        names = select(registry, args.only, args.report_only)
        option_groups(args.extra)
        if args.metalfx_defect_allowlist and (not args.validate or not names or any(n not in METALFX_DEFECT_KEYS for n in names)):
            raise ValueError(f"--metalfx-defect-allowlist needs --validate and only the keys {', '.join(METALFX_DEFECT_KEYS)} (WP EXCL "
                             "decision 1: a scoped framework-defect allowlist, never a global one)")
    except (RegistryError, ValueError) as error:
        parser.error(str(error))
    out, binary = args.out.resolve(), args.binary.resolve()
    suffix = variant_suffix(args.variant, args.signal, args.family, args.validate)
    native_suffix = variant_suffix(args.variant, args.signal, None, args.validate)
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
    entries = evaluate(registry, names, out, args.expect, binary, suffix, args.variant, args.family, native_suffix)
    complete = not (args.only or args.report_only)
    status, code = verdict(entries, args.expect, gates, complete)
    not_judged = len(GATE_IDS) - len(judged_gate_ids(entries))
    manifest["state"] = status
    document = {**manifest, "mode": args.expect, "status": status, "complete": complete, "gate_ids_not_judged": not_judged,
                "gates": gates, "entries": entries}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "results.json").write_text(json.dumps(document, indent=2) + "\n")
    (out / "summary.md").write_text(markdown(manifest, entries, status, gates))
    print(markdown(manifest, entries, status, gates))
    for entry in entries:  # a refused reference is named on its own line (battery steps match it)
        if entry["result"].get("refused"):
            print(f"refused {entry['key']}: {entry['result']['reason']}")
        if entry["result"].get("evaluator_error"):  # an invalid key run is named too (it ends the invocation with exit 5 after every key was judged)
            print(f"invalid {entry['key']}: {entry['result']['reason']}", file=sys.stderr)
    if not complete:  # never a phase verdict
        print(f"partial selection: {not_judged} of {len(GATE_IDS)} gate ids not judged")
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
