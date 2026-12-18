#!/usr/bin/env python3
"""F16 ticket 46 (brief 46a): the final battery of phase F16 -- the driver of rows 0-26 on ONE binary (the orchestrator's only GPU job).

  python3 -I tools/f16_battery.py plan OUT [--repo DIR] [--manifest DIR] [--from N] [--row N ...] [--markers required|all] [--allow-open-prep]
  python3 -I tools/f16_battery.py run  OUT [the same options]          (started through `zsh tools/f16_battery.sh OUT ...`, never by a writer)
  python3 -I tools/f16_battery.py self-test --out DIR --inputs BUILD_DIR --image-diff PATH [--repo DIR]
  python3 -I tools/f16_battery.py check-manifest [--repo DIR] [--manifest DIR] [--briefs DIR] [--brief ID ...]

`check-manifest` (brief 46a2) validates the manifest folder `tools/f16_battery/` (one `<brief>.json` per merged brief plus markers.json, rows.json,
pending.json, owner.json) against the merged briefs and the key registry and writes nothing.  Full mode checks every rule; `--brief ID` (repeatable)
checks only those brief files and the support files.  With the folder absent it prints one `<brief>: procedure sha256 <hex>` line per merged brief
(what the data writers copy).  Exit codes of `check-manifest`: 0 no problem, 1 problems, 2 usage (an absent briefs folder, a registry error), 5 internal.

`plan` prints every planned step, one line each (`<id> <lock> <argv>`, `<id> builtin <name>`, `<id> gate-direct <ticket> <gate>`, `# ...` for
rows and skipped steps) and the summary line `planned: ...`; it writes NOTHING (no folder, no worktree, no file).  `run` executes the same plan
inside the battery root `<OUT>/root` (a detached worktree of the phase HEAD, brief 46a A2), appends `steps.txt`, `plan.txt`, writes `head.txt`,
`binary.sha256`, `summary.json` and `table.md` under OUT and never deletes anything.  `self-test` runs the six comparator controls of brief 46a A7
on CPU inputs and writes only under `--out`.

Seams: every command of a step goes through the injectable `runner(argv, env, cwd, log_path, timeout) -> int` (a new session per command, the
process group is killed on timeout and on SIGINT / SIGTERM, tools/f16_check.py:380-398); every query the driver makes on its own (git, ctest,
shasum, image_diff, the briefs of the direct gates) goes through the injectable `query(argv, cwd, timeout) -> (exit, stdout)`.

GPU hold (F16.46, WP EXCL review, coordinator decision of 2026-12-07; defence in depth beside the activation rigs' deferred flips): every GPU job of a
correctness row -- a command step, a direct gate and its control, each 23.2 twin -- runs inside `tools/heavy_lock.py run --weight 2 --holder
battery:gpu:<step>`, so no build (weight 1) overlaps it: a build that loads the CPU stretches a cold pipeline compile past the frames an activation
window allows (attempt 7's O7-LATE of activation-matrix@csm, reproduced with 24 busy loops).  `gpu_hold` picks the GPU lock file of the hold:
`shared` (heavy_lock's default) for the `{LOCK}` steps and the heavy-aware tools (tools/gpu_lock.py sees F16_HEAVY_LOCK_WEIGHT=2 and takes no
flock, it still waits for other GPU processes); `private` (a file in OUT) for the raw-flock tools, which take the shared lock themselves; none for
CPU steps, the weight-2 wrappers already there, tools/f16_gates.py (it holds the heavy lock per gate; a holder never acquires again) and row 24
(the timing window runs alone after its quiet check).  The plan lists the held steps in one `# GPU hold` line; the judged argv stays the step's.
The wait for the hold is bounded (review 2 of WP EXCL, finding 4): heavy_lock polls the GPU file without blocking while it holds both slots,
so a blocking tools/gpu_lock.py waiter can win every release and the hold would block every build until the step's timeout.  Every hold
passes `--timeout GPU_HOLD_WAIT_SECONDS` (the runner's budget grows by the same bound: the wait is never charged to the command), and
heavy_lock's busy exit (4, `heavy_lock: busy (weight 2, holder battery:gpu:...)`) ends the step BUSY (hold_busy), never FAIL.  A blocking
flock after the slots was not taken: it has no timeout and a tools/gpu_lock.py holder whose command asks for a heavy slot would deadlock it.
Under an outer weight-2 holder (the battery itself wrapped by heavy_lock) both slots and the shared GPU file are already held: `shared` and
unheld steps run as they are, a `private` step is REFUSED (UsageError) -- its raw-flock tool takes the shared file itself and would find it
held by the outer holder.

Row 24 (the D2 band and costs) is a separate invocation: `--row 24` never combines with another row or `--from`.
Exit codes of `plan` / `run`: 0 every executed step met its expectation (PASS, OPEN-OWNER, MANUAL, SKIPPED), 1 a step failed or the invocation was
interrupted, 2 usage error or a refused precondition, 5 internal error (traceback).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import dataclasses
import fnmatch
import hashlib
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parent
sys.path.insert(0, str(HERE))
import f15_check  # noqa: E402
import f16_brief  # noqa: E402
import f16_check  # noqa: E402
import f16_o7_shim  # noqa: E402
import f16_patch_build  # noqa: E402
import f16_user_presets  # noqa: E402
import gpu_process_watch  # noqa: E402

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERNAL = 0, 1, 2, 5

# --- named constants (every number of A2-A8 with its source) --------------------------------------------------------------------------
DEFAULT_TIMEOUT = 7200          # brief 46a A3: default step timeout
TIMEOUT_8_1 = 21600             # 6 h: the f15 run may re-render references (review F8)
TIMEOUT_9_1 = 14400             # 4 h: the F13/F14 corpus took 2 h 45 (docs/F15_HANDOFF.md:278-280)
TIMEOUT_ROW18 = 28800           # 8 h: about 450 keys plus the clip evaluations (review F8)
GATE_DEFAULT_TIMEOUT = 600      # tools/f16_gates.py:66
QUERY_TIMEOUT = 120             # seconds of one driver query
PAUSE_ROWS = (8, 9, 12, 17, 18, 19, 20)  # ticket 46 "Battery rules": battery_pause between these rows
PAUSE_ARGS = ["--rest", "300", "--low", "40", "--high", "60"]  # tools/battery_pause.py:84-89
DISK_BUILD_GIB = 1              # one Release or Debug build of the root (measured 0.65 GiB)
DISK_F15_CHECK_GIB = 16         # the 01b f15-check out measured 15.4 GiB
DISK_CORPUS_GIB = 1             # the F13/F14 corpus out measured 0.84 GiB
DESCRIPTOR_LIMIT = 2876         # decision 13 (row 25.1)
CODE_PATHS = ("shaders", "src", "cmake", "CMakeLists.txt", "CMakePresets.json", "tests", "tools")  # review F20, R26
CODE_PATHS_EXCLUDED = ("tools/f16_battery/",)
# closure round (attempt 7): row 24 refuses while one of these runs (tools/f16_battery.py check_quiet)
# `ps -axo pid=,ppid=,comm=,args=` lines; a heavy_lock.py run process is a holder or a waiter (weight-1 waiters publish no pending marker)
BUILD_PROCESS = re.compile(r"^\s*\d+\s+\d+\s+(\S*/)?(ninja|clang(\+\+)?|clang-\d+|metal|metallib|metal-tt|ld)\s|\bcmake\s+--build\b|heavy_lock\.py\s+run\b")
TERRAIN_MATERIALS_DIR = "/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51/build/terrain-materials"  # residue W3-R2
# Battery attempt 4 (2026-12-04): worktrees have no assets/sponza (gitignored, .gitignore:34), and tools that run from a tree's root
# name the scene relatively (tools/f7_f8_check.py:73, :89, :100, :119; 14a.e6), so 20a.c4 / 20a.c5 / gate 20B1-F7F8 failed with 'Required
# scene failed to load'.  1.5 and every marker's release-link step link it to the main checkout's (ignored by git: the trees stay clean).
SPONZA_DIR = "assets/sponza"
# Battery attempt 5 (2026-12-05): f16-base-41 = the F15 base plus only ee95ed08's MetalFX 41.1 listing (build/f16-base-41/PROVENANCE.txt):
# build/f16-base fails every temporal case on macOS 27.3 (METALFX-LIFETIME, framework 41.1 release off), so 20a.c5 compares against it.
# Closure attempt 7 (F78, 2026-12-06): f16-base-41-f78 = f16-base-41's tree plus only the F78 --debug-visibility check (PROVENANCE.txt), the
# F15 base of steps F78.c5 / F78.c6; f16-base-41 itself stays the red proof F78.r1 / r2.
INPUT_LINKS = ("f16-base", "f16-base-41", "f16-base-41-f78", "f16-baseline", "reference-f16-base", "reference-f16-base-apple9", "reference-f16-base-control", "khronos-corpus")
REFERENCE_FOLDERS = ("reference-f16-base", "reference-f16-base-apple9", "reference-f16-base-control")
CLIP_SCENARIOS = ("mirror", "roughness", "moving-light", "disocclusion", "rough-emitter", "probe-box")  # tools/f16_corpus_freeze.sh:33-41
EXACT_SCENES = ("sponza-d2", "cornell-restir", "cornell-clustered-ssr", "manylights-restir", "grid-sky")  # ticket 01b
APPLE9_SCENARIOS = ("combo-all-lobes-sun", "subsurface-volumetric-sun", "layers-patch", "transmission-glass-behind-glass",
                    "transmissive-shadow-pane-sun@rt", "texture-coat-sun")  # tools/f16_apple9.sh:72
VARIANT_ONLY_KINDS = ("ovf-pair", "pr-ovf-pair", "m1-roi", "ovf-lit")  # tools/f16_keys/13b.py:97-100, 12.py:366-368, 26.py:382-384,
                                                                     # 19.py ovf_lit (brief 19b: fails outside --variant overflow)
DEFAULT_DERIVED_RIG_KEYS = (  # the nine derived rig keys the merged procedures name (tools/f16_check.py derive_rig_key)
    "dec-overflow/rig=decal-footprint", "dec-overflow/rig=decal-footprint-half", "dec-overflow/rig=decal-footprint-mirrored",
    "dec-overflow/rig=decal-equals-material-restir", "dec-overflow-textured/rig=decal-textured", "dec-overflow-normal/rig=decal-normal-plane",
    "dec-overflow-normal/rig=decal-normal-sphere", "dec-overflow/rig=decal-attached", "dec-overflow/rig=decal-order")
REQUIRED_CONTROLS = {  # ticket 46 row 18 (binding)
    "PYR-1": {"controls": ("box",)}, "PR-1": {"controls": ("no-far",)}, "DEC-1": {"controls": ("decals-off",)},
    "DEC-6": {"controls": ("no-overflow",), "keys": ("dec-overflow", "dec-overflow-textured", "dec-overflow-normal")},
    "DEC-7": {"controls": ("emission-guide",)}, "DEC-8": {"controls": ("attach",)}, "DEC-9": {"controls": ("order",)},
    "RAS-1": {"controls": ("no-offset", "no-foreground-test", "edge-clamp")}}
EXPECTED_RED_F15 = ("aniso-narrow-sun", "combo-all-lobes-env")  # docs/F15_HANDOFF.md:302 (RED only by these two)
F15_TUPLE = ("gates_pass", "expectation_met", "discriminating", "pending")
# Battery triage 2026-12-02 (attempt 2, 8.2): f15_check keys that F16 tickets ADDED after the 01b baseline (absent from its table by
# construction).  Row 8.2 accepts one only when the candidate runs it green with a discriminating control (gates pass, expectation met,
# discriminating, nothing pending); anything else present on one side only stays a finding.
F16_ADDED_F15_KEYS = {"coverage-shadow-panes-sun@rt": "18a1 (1dfcc2f3)", "coverage-shadow-panes-sun@csm": "18b1 (a79f7bbf)"}
F13_FIELDS = ("state", "gating_passed", "functional_passed", "independent_reference_pending")
REGISTRATION_EXCLUDED = {"tools/test_f16_build.py": "the B0 harness's own test, registered by no ticket (review F17, R23)",
                         "tools/test_f16_writer_audit.py": "the B0 harness's own test, registered by no ticket (review F17, R23)"}
REGISTRATION_NAMED = ("test_f16_band", "test_f16_archive_metrics", "test_f16_check", "test_f16_clip_check", "test_f16_activation_check",
                      "test_f16_reference", "test_f16_raster_reference", "test_f16_particles_reference", "test_f16_reference_decal",
                      "test_f16_decal_overflow", "test_f16_corpus", "test_f16_costs")  # ticket 46 row 2
REGISTRATION_CPP = ("tests/test_f16_layouts.cpp", "tests/test_decal_scene.cpp", "tests/test_decal_math.cpp")
BASE_ALLOCATION_RANGES = {"f15-check report.json": (16, 123), "f13-f14 renderer.json": (61, 426), "apple9-f15 <s>-<fam>.json": (85, 97),
                          "clips (brief 42b)": (77, 82)}  # brief 46a "Code at the base" (review F9)
FAIL_CLASSES = ("TWIN-HIGHER", "O7-NONZERO", "O7-MISSING", "O7-LATE", "O7-NOTRACE", "O7-CUT", "O7-CONTROL-BROKEN")  # O7-LATE / O7-NOTRACE /
# O7-CUT: o7_twin_verdict; O7-CONTROL-BROKEN: o7_expected (WP EXCL)
O7_SUFFIXES = ("@apple9", "@validate", "@overflow")
ROW_TITLES = {0: "preflight", 1: "build and hashes", 2: "unit tests", 3: "Metal host syntax",
              4: "visual_check, 8 benches, API + shader validation, each graph debug flag", 5: "variants",
              6: "archive, hitches, JIT, XPC, runtime activation", 7: "exactness", 8: "f15_check", 9: "F13/F14 corpus",
              10: "F5 / F6 self-checks", 11: "F15 forced Apple9, WITH --pipeline-sync", 12: "F15 round-2/3 fixtures",
              13: "chess rigs, O7, validation; chess king / queen bound", 14: "spot falloff", 15: "F15.2 permutation equivalence",
              16: "forced indexed overflow", 17: "Khronos corpus", 18: "f16_check: every decision-12 id through the runner",
              19: "F16 forced Apple9, WITH --pipeline-sync", 20: "temporal clips", 21: "F16 self-checks", 22: "validation layers",
              23: "allocations and leaks", 24: "D2 band and costs", 25: "archive", 26: "archive build time"}
ROW_ORIGINS = {0: "F16", 1: "F15", 2: "F15", 3: "F15", 4: "F15 + m12", 5: "F15", 6: "F15 + F16", 7: "F15", 8: "F15", 9: "F15", 10: "F15",
               11: "F15 + N2", 12: "F15", 13: "F15", 14: "F15", 15: "F15", 16: "F15 + F16", 17: "F15 + F16", 18: "F16", 19: "F16 + N2",
               20: "F15 + F16", 21: "F16", 22: "F15 + F16", 23: "F15 + F16", 24: "F15 + F16", 25: "F15 + F16", 26: "F15"}
# Battery triage 2026-12-02 (attempt 2): --with pillow, as tools/f16_apple9.sh:30 already has: the F15 texture-transform and vertex-colour
# checks of row 12 decode their PNGs with PIL (ModuleNotFoundError: No module named 'PIL' at 12.7-12.9).
UV_U = "uv run --offline --no-project --python 3.13 --with numpy --with pillow python -I".split()
UV_M = "uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy --with pillow python -I".split()

# --- lock classes (A4; the membership is the evidence of brief 46a "Code at the base") -------------------------------------------------
HEAVY_AWARE_TOOLS = ("tools/f16_check.py", "tools/f16_clip_check.py", "tools/f16_band.py", "tools/f16_costs.py", "tools/f16_apple9.sh")
RAW_FLOCK_TOOLS = ("tools/f15_check.py", "tools/f15_clip_check.py", "tools/f16_corpus.py", "tools/f16_corpus_freeze.sh", "tools/f13_f14_check.py",
                   "tools/f15_permutations.py", "tools/f15_reactive_check.py", "tools/f15_transport_check.py", "tools/f15_glass_receiver_check.py",
                   "tools/f15_walk_clip_check.py", "tools/f15_chess_check.py", "tools/f15_shadowed_hit_check.py", "tools/f15_residue_check.py",
                   "tools/f15_gi_environment_check.py")
GATES_TOOL = "tools/f16_gates.py"  # takes the heavy lock per gate: class self, never wrapped
GPU_LOCK_TOOLS = ("tools/visual_check.sh", "tools/variant_check.sh", "tools/archive_check.sh", "tools/hitch_check.sh", "tools/f6_check.sh",
                  "tools/f16_exact.sh", "tools/f16_activation_check.sh", "tools/f13_overflow_emission_check.sh",
                  "tools/f15_lobe_guide_overflow_check.sh", "tools/f15_subsurface_overflow_check.sh", "tools/f15_transport_overflow_check.sh",
                  "tools/f16_overflow_environment_check.sh", "tools/hot_reload_check.sh", "tools/f16_reactive_check.sh",
                  "tools/f15_texture_transform_check.py", "tools/f15_texture_transform_secondary.py", "tools/f15_texture_transform_layers.py",
                  "tools/f15_vertex_color_check.py", "tools/f15_vertex_color_secondary.py", "tools/f15_gi_glass_shadow_check.py",
                  "tools/f15_unlit_gi_check.py", "tools/f15_unlit_lights_check.py", "tools/f15_aniso_lobe_check.py", "tools/f15_chess_validate.py",
                  "tools/f15_spot_falloff_check.py", "tools/f7_f8_check.py",
                  "tools/f16_backend_validation.py")   # closure round (decision D1): validation of the pyramid / depth-copy backend processes
GPU_LOCK_COMMANDS = ("phosphor", "leaks")
HEAVY2_TOOLS = ("tools/archive_build_time.py",)
NONE_TOOLS = ("tools/f16_user_presets.py", "tools/syntax_check_macos.sh", "tools/f16_archive_metrics.py", "tools/battery_pause.py",
              "tools/f16_reference.py", "tools/f16_lit_compare.py", "tools/f16_vc_assets.py", "tools/f16_absence.py", "tools/f16_collect.py",
              "tools/f16_activation_allocations.py", "tools/f16_particles_reference.py")   # the last: CPU numpy on dumps (closure a7, PAR5)
NONE_COMMANDS = ("ctest", "git", "stat", "jq", "diff", "cmp", "test", "shasum", "ls", "true", "echo")
DECLARABLE_LOCKS = ("none", "self", "gpu_lock")
SHADER_VALIDATION_FLAGS = ("--no-pipeline-archive", "--pipeline-sync")   # decision D1 (2026-12-06): what a shader-validated renderer run carries (an `async: true` step: the first only)
CLOSURE_BRIEFS = ("46c",)   # closure round (attempt 7): the one ticket-46 brief that is a manifest brief (tools/f16_closure_merge.py writes it)
TIMING_TOOLS = ("tools/f16_costs.py", "tools/f16_band.py")   # closure round: timing tools run only in row 24 (the quiet, last invocation)
# BUSY_RULES: the busy exit code of each tool (module docstrings / lines of brief 46a "Code at the base"; NOT all 4).
BUSY_RULES = {"f16_check.py": 4, "f16_clip_check.py": 4, "f16_costs.py": 4, "f16_band.py": 4, "f16_corpus.py": 4, "f15_check.py": 4,
              "f15_chess_check.py": 4, "f15_transport_check.py": 4, "f15_glass_receiver_check.py": 4, "f15_shadowed_hit_check.py": 4,
              "f15_walk_clip_check.py": 4, "f15_residue_check.py": 4, "f15_gi_environment_check.py": 4,
              "f15_permutations.py": 3, "f15_reactive_check.py": 3, "f15_clip_check.py": 3, "f13_f14_check.py": 1}
BUSY_REGEX = re.compile(r"GPU busy|another cooperating Phosphor GPU verification owns the lock")

# --- the manifest layer (brief 46a2 B1-B4): every name and number with its source ---------------------------------------------------------
SCHEMA_BRIEF = "phos.f16-battery-brief.v1"          # B2: the schema ids of the five file kinds
SUPPORT_SCHEMAS = {"markers.json": "phos.f16-battery-markers.v1", "rows.json": "phos.f16-battery-rows.v1",
                   "pending.json": "phos.f16-battery-pending.v1", "owner.json": "phos.f16-battery-owner.v1"}
ENTRY_CLASSES = ("row", "step", "marker", "manual", "prep", "owner", "merge-time", "superseded", "none")   # B2: classes of a step entry
GATE_CLASSES = ("gate", "row", "marker", "retired", "superseded")                                             # B2: classes of a gates-map entry
PHASES = ("pre", "post")                            # B2: `phase`; `pre` only in rows 2-26 (a row-1 pre step would run before 1.1 creates the root, R11)
MIN_ANCHOR_LENGTH = 12                              # B2: an anchor is at least 12 characters
MANUAL_DEFAULT_ROW = 26                             # R15: a manual entry without `row` is recorded when row 26 runs
FIRST_ROW, LAST_ROW = 1, 26                         # B2: `row` of a step, a gate entry or a rows.json invocation
CLIP_PAUSE_ARGS = ["--rest", "120", "--low", "40", "--high", "60"]   # .scratch/f16/briefs/42b.md:801-803 (before EVERY clip --run, review F13)
MARKER_BUILD_JOBS = "8"                             # B4 1.8: `cmake --build ... -j 8`
MARKER_BUILD_TARGETS = ("phosphor",)                # closure attempt 7: a marker's steps use its phosphor binary only ({MBIN}, {MDEBUG});
                                                   # the two hashed metallibs are dependencies of that target.  `all` also compiles the
                                                   # doctests, which a red-first CONTROL tree (an old engine with newer src/testbench and
                                                   # tests/: ctl-27-f3, ctl-27b-f3-rig, ctl-29-f3-rig) cannot compile by construction.
MARKER_PRESETS_TOOL = "tools/f16_user_presets.py"
PROCEDURE_START = re.compile(r"^## Orchestrator procedure")          # B2 "Procedure text rule"
PROCEDURE_START_PARAGRAPH = "Orchestrator procedure (not yours)"
PROCEDURE_END = re.compile(r"^## ")
BRIEF_FENCE = "```json f16-brief"
TYPE_FIELDS = {  # B2 step types: type -> (required fields, optional fields)
    "f16-run": (("only", "out", "expect"), ("variant", "family", "signal", "extra", "validate", "timeout")),
    "compare-files": (("left", "right"), ()),
    "command": (("argv", "expect_exit"), ("env", "lock", "expect_regex", "reject_regex", "timeout", "disk_gib", "min_free_gib", "async", "async_why",
                                         "sv_script")),
    "log-check": (("out", "keys"), ("suffix", "require", "forbid")),
    "report-check": (("out", "keys", "fields"), ("suffix",)),
    "gate": (("ticket", "gates"), ()),
    "clip": (("group", "subdir", "timeout", "min_free_gib", "continue_exits"), ("disk_gib",)),
    # closure round (attempt 7): a recorded patch on the root's or a marker's commit, built, then one embedded run judged red or green
    "patch-run": (("patch", "patch_sha256", "base", "run", "expect"), ("red_exit", "red_regex"))}
PATCH_RUN_TYPES = ("command", "f16-run")                      # the types a patch-run embeds
PATCH_DIR = "tools/f16_battery/patches/"                       # where a patch-run's patch lives
PATCH_CACHE = "build/f16-patch-cache"                          # under {PHASE}: patch trees and build slots (tools/f16_patch_build.py)
NEVER_RED_EXITS = (2, 4, 124, 126, 127)                        # usage, internal, timeout, not executable, not found: never a red
PATCH_REFUSED = ("DEBUG", "MB", "MBIN", "MROOT", "MDEBUG")      # placeholders a patch-run's run may not name
CLASS_FIELDS = {  # B2: class -> (required, optional) beyond id / anchor / class / why; the typed classes also take the fields of their type
    "row": (("row",), ()), "step": (("row", "type"), ("phase", "owner")),
    "marker": (("row", "type", "marker", "required", "cwd"), ("phase", "owner", "debug")),
    "manual": ((), ("row", "owner")), "prep": (("check",), ("owner",)), "owner": (("owner",), ("row", "phase", "type")),
    "merge-time": ((), ()), "superseded": (("by",), ()), "none": ((), ())}
GATE_FIELDS = {  # B2 gates map: class -> (required, optional) beyond class / why
    "gate": (("row",), ()), "row": (("row",), ()), "marker": (("row", "marker", "required"), ()), "retired": ((), ()), "superseded": (("by",), ())}
PREP_CHECKS = ("allowlist", "process_set", "script_functions")   # B4 0.3
ROWS_KEYS = ("18", "19", "22")                       # B2 rows.json: the rows with a partition
INVOCATION_FIELDS = (("id", "only", "why"), ("variant", "signal", "extra", "validate", "timeout"))   # B2 rows.json invocation
BACKEND_SELECTOR = "capture-and-backend-rest"  # WP EXCL decision 2 (backend_rest); under validate: the strip-all rigs left out (VALIDATION_STRIPPED)
SELECTORS = ("rest", "capture-rest", BACKEND_SELECTOR)
FILE_ID = re.compile(r"^([0-9A-Za-z]+)\.([A-Za-z0-9_-]+)$")          # B2: `<brief>.<label>` (the label has no dot: executor parts follow it)
BRIEF_FILE = re.compile(r"^([0-9A-Za-z]+)\.json$")
MARKER_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
OWNER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
GATE_STEP_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
HEX40, HEX64 = re.compile(r"^[0-9a-f]{40}$"), re.compile(r"^[0-9a-f]{64}$")
MARKER_SOURCE = re.compile(r"^(branch f16-battery/(?P<branch>[A-Za-z0-9_-]+)|first-parent (?P<merge>[0-9a-f]{40})|commit (?P<commit>[0-9a-f]{40}))$")
PLACEHOLDER_MARKER = ("MB", "MBIN", "MROOT", "MDEBUG")   # 46a A2: the marker placeholders
CHECK_MANIFEST_SCRATCH = "build/f16-check-manifest"       # B3: the throwaway Context of check-manifest (never created)


def _base(path):
    return os.path.basename(str(path))


def _tables():
    table = {}
    for names, cls in ((HEAVY_AWARE_TOOLS, "self"), (RAW_FLOCK_TOOLS, "self"), ((GATES_TOOL,), "self"), (GPU_LOCK_TOOLS, "gpu_lock"),
                       (GPU_LOCK_COMMANDS, "gpu_lock"), (HEAVY2_TOOLS, "heavy2"), (NONE_TOOLS, "none"), (NONE_COMMANDS, "none")):
        for name in names:
            table[_base(name)] = cls
    return table


TOOL_CLASSES = _tables()


# --- errors, findings ------------------------------------------------------------------------------------------------------------------
class UsageError(RuntimeError):
    """Usage error or refused precondition (exit 2)."""


class PlanError(UsageError):
    """A step the plan cannot accept (a lock-class violation, an unknown placeholder, an overlapping partition)."""


@dataclass(frozen=True)
class Problem:
    subject: str
    text: str

    def __str__(self):
        return f"{self.subject}: {self.text}"


@dataclass
class Findings:
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def add(self, subject, text):
        self.problems.append(Problem(str(subject), text))

    def names(self):
        return [p.subject for p in self.problems]

    @property
    def ok(self):
        return not self.problems


# --- the manifest boundary (A9; brief 46a2 replaces the body of load_manifest and nothing else) ------------------------------------------
@dataclass(frozen=True)
class Manifest:
    steps: dict = field(default_factory=dict)             # (row, "pre" | "post") -> [Step]
    markers: tuple = ()
    partition: dict = field(default_factory=dict)         # "18" | "19" | "22" -> [Invocation]
    exclusions: dict = field(default_factory=dict)        # key -> reason (row 18 completeness)
    owner_answers: dict = field(default_factory=dict)     # owner item -> answer (None = open)
    accepted_changes: dict = field(default_factory=dict)  # "8" -> {scenario: ticket} (row 8)
    # brief 46a2 (R13): appended after the six, each with an empty default (46a's positional order and EMPTY_MANIFEST are unchanged)
    files: tuple = ()                                     # the loaded file names
    marker_specs: dict = field(default_factory=dict)      # name -> {"commit", "source", "required": bool, "debug": bool}
    prep: tuple = ()                                      # the 0.3 Steps
    coverage: tuple = ()                                  # (brief, file id, class, why) of every entry that makes no step
    o7_listed: dict = field(default_factory=dict)         # WP EXCL: rows.json `o7_listed`, report name pattern -> why it has no O7 twin
    o7_binaries: dict = field(default_factory=dict)       # WP EXCL: rows.json `o7_binaries`, program name pattern -> why its runs get no twin
    o7_controls: dict = field(default_factory=dict)       # WP EXCL: rows.json `o7_controls`, key -> {control -> {"o7_expect", "why"}}
    o7_expected_reports: dict = field(default_factory=dict)  # 7c 23.2: rows.json `o7_expected_reports`, report name pattern -> spec


EMPTY_MANIFEST = Manifest()


def load_manifest(path):
    """EMPTY_MANIFEST when `path` is absent or holds no file; else the Manifest of every file of the folder (brief 46a2 B2 "In-memory form").

    Checks only what needs no brief text and no registry; any problem raises UsageError naming every one (`check-manifest` lists them too)."""
    target = pathlib.Path(path) if path is not None else None
    if target is None or not target.exists():
        return EMPTY_MANIFEST
    if target.is_dir() and not any(p.is_file() for p in target.rglob("*")):
        return EMPTY_MANIFEST
    data = read_manifest_folder(target)
    if data.problems:
        raise UsageError(f"manifest files present at {target} do not load (check-manifest lists every problem): " + "; ".join(data.problems))
    return build_manifest(data)


# --- steps -----------------------------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    id: str = ""
    row: int = 0
    name: str = ""
    kind: str = "command"              # command | gate-direct | builtin | manual
    argv: list = field(default_factory=list)   # a template: placeholders are expanded right before the step
    lock: str = "none"                 # derived by validate_step at plan time
    env: dict = field(default_factory=dict)
    cwd: str = "{ROOT}"
    expect_exit: tuple = (0,)
    expect_regex: object = None        # one regex or a list of regexes (all must match, re.M)
    reject_regex: object = None
    fatal: bool = False
    timeout: int = DEFAULT_TIMEOUT
    disk_gib: float = None
    owner: str = None
    marker: str = None
    source: str = "ticket"
    builtin: str = None
    args: dict = field(default_factory=dict)
    pre: list = field(default_factory=list)    # (action, args) before the command
    post: list = field(default_factory=list)   # (action, args, always) after the command
    plan_text: str = None
    declared_lock: str = None
    min_free_gib: float = None
    hold: str = None                   # F16.46: the GPU hold of the step's jobs (gpu_hold: shared | private | None), set at plan time


@dataclass
class Options:
    from_row: int = None
    rows: tuple = ()
    markers: str = "required"
    allow_open_prep: bool = False
    steps: tuple = ()                  # battery triage 2026-12-03: --step ID (targeted rerun: rows 0-1, rows named by --row / --from whole, plus the named steps and their row pauses)
    o7_only: tuple = ()                # 7c 23.2: --o7-only PATTERN, 23.2 re-runs only the jobs whose folder matches (o7_seed_jobs)


@dataclass
class Invocation:
    step_id: str = ""
    only: list = field(default_factory=list)
    variant: str = None
    family: str = None
    validate: bool = False
    api_only: bool = False
    signal: str = None
    shader_rt: bool = False            # decision D1 (2026-12-06): the RT keys of a validate invocation under API + shader validation, own folder
    timeout: int = None
    extras: list = field(default_factory=list)
    selector: str = None               # brief 46a2 (R13): "rest" | "capture-rest" for a rows.json selector invocation (resolved by Battery.partition)


def selected_rows(options):
    rows = set(options.rows)
    for row in rows:
        if not 0 <= row <= 26:
            raise UsageError(f"--row {row}: rows are 0-26")
    if options.from_row is not None and not 0 <= options.from_row <= 26:
        raise UsageError(f"--from {options.from_row}: rows are 0-26")
    if 24 in rows and (len(rows) > 1 or options.from_row is not None):
        raise UsageError("row 24 (a timing window) never shares an invocation with another row or --from: run it as --row 24 alone")
    for step in options.steps:
        if not re.fullmatch(r"\d+\.\S+", step):
            raise UsageError(f"--step {step}: expected ROW.ID")
        rows.add(int(step.split(".")[0]))
    if 24 in rows and options.steps and (len(rows) > 1 or options.from_row is not None):
        raise UsageError("row 24 (a timing window) never shares an invocation with another row or --from: run it as --row 24 alone")
    if not rows and options.from_row is None:
        rows = {r for r in range(27) if r != 24}
    elif options.from_row is not None:
        rows |= {r for r in range(options.from_row, 27) if r != 24}
    rows.add(0)
    return sorted(rows)


# --- seams -----------------------------------------------------------------------------------------------------------------------------
POPEN = subprocess.Popen
KILLPG = os.killpg
SIGNAL = signal.signal
_CURRENT = {"pid": None}


def default_runner(argv, env, cwd, log_path, timeout):
    """One command in its own session with stdout and stderr in the log; a timeout kills the whole process group (tools/f16_check.py:380-398)."""
    with open(log_path, "wb") as log:
        process = POPEN(list(argv), stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=dict(os.environ, **env), start_new_session=True)
        _CURRENT["pid"] = process.pid
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                KILLPG(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()
            process.wait()
            log.write(f"\ntimeout after {timeout} s (process group killed)\n".encode())
            log.flush()
            return 124
        finally:
            _CURRENT["pid"] = None


def default_query(argv, cwd, timeout):
    try:
        result = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except FileNotFoundError as error:
        return 127, str(error)
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout} s"
    return result.returncode, result.stdout + (result.stderr if result.returncode else "")


# --- paths, step folders, attempts, steps.txt ---------------------------------------------------------------------------------------
STEP_LINE = re.compile(r"^(\d\d:\d\d:\d\d) row (\d+) step (\S+) r(\d+) exit (-?\d+) (PASS|FAIL|OPEN-OWNER|MANUAL|SKIPPED|BUSY) (.+)$")


@dataclass
class StepRecord:
    time: str
    row: int
    id: str
    k: int
    exit: int
    verdict: str
    name: str


def _row_name(step_id):
    return f"{int(str(step_id).split('.', 1)[0]):02d}"


def _step_dir(out, step_id):
    return pathlib.Path(out) / "rows" / _row_name(step_id) / str(step_id)


def next_run(out, step_id):
    base = _step_dir(out, step_id)
    highest = 0
    if base.is_dir():
        for child in base.iterdir():
            found = re.fullmatch(r"r(\d+)", child.name)
            if found:
                highest = max(highest, int(found.group(1)))
    return highest + 1


def step_folder(out, step_id, k=None):
    return _step_dir(out, step_id) / f"r{next_run(out, step_id) if k is None else k}"


def step_log(out, step_id, k=None, suffix=""):
    run = next_run(out, step_id) if k is None else k
    return pathlib.Path(out) / "rows" / _row_name(step_id) / f"{step_id}.r{run}{suffix}.log"


def read_steps(out):
    path = pathlib.Path(out) / "steps.txt"
    records = []
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            found = STEP_LINE.match(line)
            if found:
                t, row, sid, k, code, verdict, name = found.groups()
                records.append(StepRecord(t, int(row), sid, int(k), int(code), verdict, name))
    return records


def newest_pass_run(out, step_id):
    """The folder of the newest run of `step_id` whose steps.txt line is PASS (None when there is none)."""
    runs = [r for r in read_steps(out) if r.id == step_id and r.verdict == "PASS"]
    return step_folder(out, step_id, runs[-1].k) if runs else None


def o7_rerun(out):
    """The 23.2 run 23.1 classes against: the newest PASS run, else the newest run of any verdict (WP EXCL: a 23.2 that FAILS on an O7-LATE
    twin still holds every twin, and 23.1 then lists each report's own class and labels instead of O7-MISSING for all of them)."""
    runs = [r for r in read_steps(out) if r.id == "23.2"]
    passed = [r for r in runs if r.verdict == "PASS"]
    chosen = passed or runs
    return step_folder(out, "23.2", chosen[-1].k) if chosen else None


def next_attempt(out):
    base = pathlib.Path(out) / "f16-check"
    highest = 0
    if base.is_dir():
        for child in base.iterdir():
            found = re.fullmatch(r"a(\d+)", child.name)
            if found:
                highest = max(highest, int(found.group(1)))
    return highest + 1


def attempt_folder(out, n):
    return pathlib.Path(out) / "f16-check" / f"a{n}"


def choose_attempt(out):
    """The attempt rows 19 / 22 judge: the newest PASS `completeness a<N>` line, else the newest such line, else None."""
    lines = []
    for record in read_steps(out):
        found = re.fullmatch(r"completeness a(\d+)", record.name)
        if found:
            lines.append((int(found.group(1)), record.verdict == "PASS"))
    passing = [n for n, ok in lines if ok]
    if passing:
        return passing[-1]
    return lines[-1][0] if lines else None


def resolve_check(out, row, strict=False, current=None, row18_selected=True):
    """{CHECK}: row 18 uses its own attempt; rows 19-23 the attempt of the newest completeness line (None = none yet)."""
    if row == 18:
        if current is not None:
            return attempt_folder(out, current)
        highest = next_attempt(out) - 1
        return attempt_folder(out, highest if strict and highest >= 1 else highest + 1)
    chosen = choose_attempt(out)
    if chosen is not None:
        return attempt_folder(out, chosen)
    return attempt_folder(out, next_attempt(out)) if (not strict and row18_selected) else None


def read_sha(out):
    """The sha256 of {BIN} (the first line of binary.sha256), or None while the file does not exist."""
    path = pathlib.Path(out) / "binary.sha256"
    if path.is_file():
        first = path.read_text().splitlines()[:1]
        if first and re.match(r"^[0-9a-f]{64}  ", first[0]):
            return first[0][:64]
    return None


def write_binary_sha256(out, paths):
    """`shasum -a 256` format: <64 hex><two spaces><absolute real path>, one line per file (never overwrites a different record)."""
    out = pathlib.Path(out)
    lines = [f"{hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()}  {os.path.realpath(p)}" for p in paths]
    target = out / "binary.sha256"
    text = "\n".join(lines) + "\n"
    if target.exists() and target.read_text() != text:
        raise UsageError(f"{target} exists with other hashes: the battery never overwrites its record")
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def check_resume(out):
    """`--from N` / `--row N` without row 1: every file listed in binary.sha256 must still hash to its recorded value."""
    target = pathlib.Path(out) / "binary.sha256"
    if not target.is_file():
        raise UsageError(f"binary changed since row 1: {target} does not exist (row 1 never ran)")
    for line in target.read_text().splitlines():
        found = re.match(r"^([0-9a-f]{64})  (.+)$", line)
        if not found:
            raise UsageError(f"binary changed since row 1: unreadable line {line!r} of {target}")
        path = pathlib.Path(found.group(2))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != found.group(1):
            raise UsageError(f"binary changed since row 1: {path}")


class Context:
    """The paths of one battery (brief 46a A2): OUT = {O}, the phase worktree {PHASE}, the battery root {ROOT} and its builds."""

    def __init__(self, out, phase, manifest_dir=None, marker=None, patch_root=None, base_root=None):
        self.out = pathlib.Path(os.path.abspath(out))
        self.phase = pathlib.Path(os.path.abspath(phase))
        self.root = self.out / "root"
        self.b = self.root / "build" / "release"
        self.bin = self.b / "phosphor"
        self.debug = self.root / "build" / "debug"
        self.manifest_dir = pathlib.Path(os.path.abspath(manifest_dir)) if manifest_dir else None
        self.marker = marker
        # closure round: a patch-run's run expands {ROOT} {B} {BIN} to the PATCH tree and {BASE_ROOT} {BASE_BIN} to its unpatched base
        self.base_root = pathlib.Path(base_root) if base_root else None
        if patch_root:
            self.root = pathlib.Path(patch_root)
            self.b = self.root / "build" / "release"
            self.bin = self.b / "phosphor"
            self.debug = None

    def marker_root(self):
        if not self.marker:
            raise UsageError("a marker placeholder outside a marker step")
        return self.out / "markers" / self.marker / "root"


# --- placeholders (A2) -----------------------------------------------------------------------------------------------------------------
TOKEN = re.compile(r"\{([^{}]+)\}")


def _lock_words(ctx):
    return ["python3", "-I", f"{ctx.phase}/tools/gpu_lock.py"]


def _heavy_words(ctx, holder):
    return ["python3", "-I", f"{ctx.phase}/tools/heavy_lock.py", "run", "--weight", "2", "--holder", f"battery:{holder}", "--"]


# F16.46 (WP EXCL review): the weight-2 GPU hold of a correctness job (module docstring "GPU hold").
GPU_HOLD_EXEMPT_ROWS = (24,)   # the timing window: alone after 24.pre0's quiet check, its tools take their own locks
GPU_HOLD_WAIT_SECONDS = 1800   # review 2 of WP EXCL, finding 4: the longest a hold waits for the slots and the GPU file (heavy_lock --timeout)
HEAVY_BUSY_EXIT = 4            # tools/heavy_lock.py EXIT_BUSY
HEAVY_BUSY = re.compile(r"^heavy_lock: busy \(weight 2, holder battery:gpu:", re.M)
PRIVATE_GPU_LOCK = "gpu-hold-private.lock"   # the GPU lock file of a `private` hold (OUT/<this>): never the shared one
# The tools a `zsh -c` string declared `self` may name, by hold (beside the A4 tables, which stay brief 46a's evidence):
OWN_HEAVY_TOOLS = (GATES_TOOL, "tools/linux_container_check.sh")   # they take tools/heavy_lock.py themselves (its --heavy-lock: weight 1)
HOLD_RAW_TOOLS = (*RAW_FLOCK_TOOLS, "tools/f15_corpus.py")          # tools/f15_corpus.py:89-99: a non-blocking flock of the shared file
HOLD_AWARE_TOOLS = (*HEAVY_AWARE_TOOLS, "tools/f16_battery/patches/ctrl_step.py")   # ctrl_step.py:191-192 skips gpu_lock.hold at weight 2


def gpu_hold(argv, declared=None):
    """The GPU lock file of the weight-2 hold an expanded command needs: "shared", "private" or None (no hold).  A `zsh -c` string declared
    `self` must name a tool of OWN_HEAVY_TOOLS, HOLD_RAW_TOOLS or HOLD_AWARE_TOOLS (PlanError otherwise: no GPU job runs unheld by omission)."""
    wrapper, inner = strip_wrapper(argv)
    if wrapper == "heavy2":
        return None   # a build or archive_build_time.py: already weight 2
    if wrapper == "gpu_lock":
        return "shared"   # tools/gpu_lock.py under F16_HEAVY_LOCK_WEIGHT=2 takes no flock (a flock of its own would wait for the hold)
    name, extra = command_tool(inner)
    if name == "shell-c":
        if declared != "self":
            return None   # declared none: CPU only (a declared gpu_lock string has the wrapper, above)
        text = extra or ""
        own, raw, aware = ([_base(t) for t in table if _base(t) in text] for table in (OWN_HEAVY_TOOLS, HOLD_RAW_TOOLS, HOLD_AWARE_TOOLS))
        if own:
            if raw or aware:
                raise PlanError(f"GPU hold: a `zsh -c` string names {own}, which take the heavy lock themselves, beside GPU tools {raw + aware}")
            return None
        if raw and aware:
            raise PlanError(f"GPU hold: a `zsh -c` string names raw-flock tools {raw} and heavy-aware tools {aware}: split the step")
        if not raw and not aware:
            raise PlanError("GPU hold: a `zsh -c` string declared self names no tool of a known GPU hold: " + text[:200])
        return "private" if raw else "shared"
    if name in {_base(t) for t in RAW_FLOCK_TOOLS}:
        return "private"   # it takes the shared lock itself, non-blocking: a hold of that file would make it busy
    if name in {_base(t) for t in HEAVY_AWARE_TOOLS}:
        return "shared"
    return None   # CPU-only tools and tools/f16_gates.py (it takes the heavy lock per gate)


def hold_busy(mode, code, text):
    """Review 2 of WP EXCL, finding 4: the hold itself timed out (heavy_lock's busy exit and its line in the log): the GPU is busy, the
    command never started.  False for an unheld step and for any other exit 4 (a tool's own busy rule is is_busy's)."""
    return mode is not None and code == HEAVY_BUSY_EXIT and HEAVY_BUSY.search(text or "") is not None


class HoldBusy(Exception):
    """A builtin's GPU job could not get its hold within GPU_HOLD_WAIT_SECONDS: the step is BUSY (run_builtin)."""


def gpu_hold_words(ctx, holder, mode):
    words = ["python3", "-I", f"{ctx.phase}/tools/heavy_lock.py", "run", "--weight", "2", "--holder", f"battery:gpu:{holder}",
             "--timeout", str(GPU_HOLD_WAIT_SECONDS)]
    if mode == "private":
        words += ["--gpu-lock", str(pathlib.Path(ctx.out) / PRIVATE_GPU_LOCK)]
    return [*words, "--"]


def expand_text(text, ctx, step_id=None, k=None, strict=False, check=None):
    def one(found):
        name = found.group(1)
        simple = {"O": ctx.out, "PHASE": ctx.phase, "ROOT": ctx.root, "B": ctx.b, "BIN": ctx.bin, "DEBUG": ctx.debug}
        if name in ("BASE_ROOT", "BASE_BIN"):
            if ctx.base_root is None:
                raise UsageError(f"{{{name}}} outside a patch-run")
            return str(ctx.base_root if name == "BASE_ROOT" else ctx.base_root / "build" / "release" / "phosphor")
        if name == "DEBUG" and ctx.debug is None:
            raise UsageError("{DEBUG} in a patch-run (a patch tree has no Debug build)")
        if name in simple:
            return str(simple[name])
        if name == "STEP":
            if step_id is None:
                raise UsageError("{STEP} outside a step")
            return str(step_folder(ctx.out, step_id, k))
        if name in ("MB", "MBIN", "MROOT", "MDEBUG"):
            root = ctx.marker_root()
            return str({"MB": root / "build/release", "MBIN": root / "build/release/phosphor", "MROOT": root, "MDEBUG": root / "build/debug"}[name])
        if name == "SHA":
            sha = read_sha(ctx.out)
            if sha is None:
                if strict:
                    raise UsageError("{SHA}: binary.sha256 does not exist")
                return "{SHA}"
            return sha
        if name == "CHECK":
            folder = check
            if folder is None and step_id is not None:
                folder = resolve_check(ctx.out, int(str(step_id).split(".", 1)[0]), strict)
            if folder is None:
                if strict:
                    raise UsageError("{CHECK}: no attempt folder (rows 19-22 refuse without a completeness line in steps.txt)")
                return "{CHECK}"
            return str(folder)
        if name.startswith("STEP of "):
            wanted = name[len("STEP of "):].strip()
            folder = newest_pass_run(ctx.out, wanted)
            if folder is None:
                if strict:
                    raise UsageError(f"no PASS run of {wanted}")
                return "{" + name + "}"
            return str(folder)
        if name in ("M", "U", "LOCK") or name.startswith("HEAVY:"):
            raise UsageError(f"splice placeholder {{{name}}} inside a word")
        raise UsageError(f"unknown placeholder {{{name}}}")
    return TOKEN.sub(one, text)


def expand_argv(template, ctx, step_id=None, k=None, strict=False, check=None):
    words = []
    for token in template:
        whole = TOKEN.fullmatch(token)
        name = whole.group(1) if whole else None
        if name == "M":
            words += UV_M
        elif name == "U":
            words += UV_U
        elif name == "LOCK":
            words += _lock_words(ctx)
        elif name is not None and name.startswith("HEAVY:"):
            words += _heavy_words(ctx, name[len("HEAVY:"):])
        else:
            words.append(expand_text(token, ctx, step_id, k, strict, check))
    return words


# --- lock classes and verdicts (A3, A4) --------------------------------------------------------------------------------------------------
_PYTHON = re.compile(r"^python(\d+(\.\d+)*)?$")
_UV_VALUE_OPTIONS = ("--python", "--with", "--with-requirements", "--directory", "--project")


def _is_python(word):
    return bool(_PYTHON.match(_base(word)))


def strip_wrapper(argv):
    """(wrapper, rest): wrapper is "gpu_lock", "heavy2" or None."""
    argv = list(argv)
    if len(argv) >= 3 and _is_python(argv[0]) and argv[1] == "-I":
        script = _base(argv[2])
        if script == "gpu_lock.py":
            return "gpu_lock", argv[3:]
        if script == "heavy_lock.py" and "--" in argv[3:]:
            return "heavy2", argv[argv.index("--", 3) + 1:]
    return None, argv


def command_tool(argv):
    """(tool name, extra) of a command after the transparent prefixes (env NAME=value, uv run, an interpreter, bash / zsh <script>)."""
    i, n = 0, len(argv)
    while i < n:
        word = argv[i]
        base = _base(word)
        if base == "env":
            i += 1
            while i < n and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[i]):
                i += 1
            continue
        if base == "uv":
            i += 1
            if i < n and argv[i] == "run":
                i += 1
            while i < n and argv[i].startswith("--"):
                i += 2 if argv[i] in _UV_VALUE_OPTIONS else 1
            continue
        if _is_python(word):
            i += 1
            while i < n and argv[i].startswith("-"):
                if argv[i] == "-c":
                    return "python-inline", None
                i += 1
            return (_base(argv[i]), argv[i]) if i < n else ("python", None)
        if base in ("bash", "zsh"):
            i += 1
            if i < n and argv[i] == "-c":
                return "shell-c", argv[i + 1] if i + 1 < n else ""
            while i < n and argv[i].startswith("-"):
                i += 1
            return (_base(argv[i]), argv[i]) if i < n else (base, None)
        return base, word
    return "", None


def lock_class(argv, declared=None):
    """The lock class the command needs: none | self | gpu_lock | heavy2 (wrappers are stripped; the plan derives it, never a free choice)."""
    _, inner = strip_wrapper(argv)
    name, _ = command_tool(inner)
    if name == "shell-c":
        if declared not in DECLARABLE_LOCKS:
            raise PlanError("zsh -c step needs a declared lock (none | self | gpu_lock)")
        return declared
    if name == "cmake":
        return "heavy2" if "--build" in inner else "none"
    cls = TOOL_CLASSES.get(name)
    if cls is None:
        raise PlanError(f"no lock class for {name or argv}")
    return cls


def _scan_shell_string(text, declared):
    self_names = [_base(t) for t in (*HEAVY_AWARE_TOOLS, *RAW_FLOCK_TOOLS, GATES_TOOL)]
    gpu_names = [_base(t) for t in GPU_LOCK_TOOLS]
    self_hits = [t for t in self_names if t in text]
    # `phosphor` / `leaks` count as a hit only in COMMAND position (start, after ; & | ( { do then exec, past NAME=value words): a path argument such
    # as `--binary build/release/phosphor` of a self-locking tool is not a renderer run (the real gates of ticket 43 pass exactly that).
    command_word = r"(?:^|[;&|({]|\bdo\b|\bthen\b|\bexec\b)\s*(?:env\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*(?:\S*/)?"
    gpu_hits = [t for t in gpu_names if t in text] + [w for w in GPU_LOCK_COMMANDS if re.search(command_word + rf"{w}(?:\s|$)", text)]
    if declared == "none" and (self_hits or gpu_hits):
        raise PlanError(f"zsh -c step declared lock none but the string names {self_hits + gpu_hits}")
    if declared == "self" and gpu_hits:
        raise PlanError(f"zsh -c step declared lock self but the string names gpu_lock tools {gpu_hits}")


def _gate_selection(inner, read_brief):
    ticket, only = None, []
    for i, word in enumerate(inner):
        if word == "--ticket" and i + 1 < len(inner):
            ticket = inner[i + 1]
        elif word == "--only" and i + 1 < len(inner):
            only.append(inner[i + 1])
    if ticket is None:
        raise PlanError("tools/f16_gates.py step without --ticket")
    brief = read_brief(ticket)
    gates = [g for g in brief["gates"] if not only or g["id"] in only]
    missing = sorted(set(only) - {g["id"] for g in gates})
    if missing:
        raise PlanError(f"ticket {ticket}: unknown gate ids {missing}")
    return gates


def validate_step(step, read_brief=None):
    """The lock class of an EXPANDED command step; raises PlanError for a violation of A4."""
    wrapper, inner = strip_wrapper(step.argv)
    name, _ = command_tool(inner)
    cls = lock_class(step.argv, step.declared_lock)
    if name == "shell-c":
        _, text = command_tool(inner)
        _scan_shell_string(text, step.declared_lock)
    if name == _base(GATES_TOOL):
        if wrapper:
            raise PlanError(f"{name} is never wrapped in a lock (it takes the heavy lock per gate)")
        reader = read_brief or (lambda ticket: f16_brief.read_from_phase(ticket))
        raw = [_base(t) for t in RAW_FLOCK_TOOLS]
        for gate in _gate_selection(inner, reader):
            for command in (gate["cmd"], gate["control"]["cmd"]):
                text = " ".join(command)
                for tool in raw:
                    if tool in text:
                        raise PlanError(f"gate {gate['id']} names raw-flock tool {tool}: run it as a gate-direct step, never through f16_gates.py")
        return cls
    expected = {"self": None, "none": None, "gpu_lock": "gpu_lock", "heavy2": "heavy2"}[cls]
    if cls == "self" and wrapper:
        raise PlanError(f"self-locking tool {name}: never inside a {wrapper} wrapper")
    if cls == "none" and wrapper:
        raise PlanError(f"{name} is CPU only: no lock wrapper")
    if expected and wrapper != expected:
        raise PlanError(f"{name} needs the {expected} wrapper")
    return cls


def tool_name_of(argv):
    return command_tool(strip_wrapper(argv)[1])[0]


def is_busy(argv, code, log_text):
    return BUSY_RULES.get(tool_name_of(argv)) == code and BUSY_REGEX.search(log_text) is not None


def _regexes(value):
    return [] if not value else ([value] if isinstance(value, str) else list(value))


def judge(step, argv, code, text, owner_answers):
    """PASS | FAIL | BUSY | OPEN-OWNER of one finished command (A3 verdict rules)."""
    if is_busy(argv, code, text) or hold_busy(step.hold, code, text):
        return "BUSY"
    ok = code in tuple(step.expect_exit)
    ok = ok and all(re.search(r, text, re.M) for r in _regexes(step.expect_regex))
    ok = ok and not any(re.search(r, text, re.M) for r in _regexes(step.reject_regex))
    if not ok:
        return "FAIL"
    return "OPEN-OWNER" if step.owner and owner_answers.get(step.owner) is None else "PASS"


def judge_gate(gate, code, text, control_code, control_text):
    """The evaluate rules of tools/f16_gates.py:58-84: the gate meets its exit and regex AND its control fails for the stated reason."""
    gate_ok = code == gate["expect_exit"] and all(re.search(r, text, re.M) for r in _regexes(gate.get("expect_regex")))
    control = gate["control"]
    failed = control_code != 0
    if "expect_exit" in control:
        failed = control_code == control["expect_exit"]
    if "expect_regex" in control:
        failed = failed and re.search(control["expect_regex"], control_text, re.M) is not None
    if not failed:
        return "FAIL", "non-discriminating: the control did not fail for its stated reason"
    return ("PASS", "") if gate_ok else ("FAIL", "the gate missed its expected exit or regex")


# --- selectors and the manifest-free row partitions (A6a) ----------------------------------------------------------------------------------
def variant_only(spec, name):
    kind = spec["kind"]
    # an `@overflow` name of these kinds is judged only in a --variant overflow run (26.py:204-206, 29.py ras6_dispersion)
    return kind in VARIANT_ONLY_KINDS or (kind in ("ras1-variant", "ras6-dispersion") and name.endswith("@overflow"))


def rigless_script(spec, name):
    return spec["kind"] == "script" and not spec.get("rig") and "/rig=" not in name


def rest(registry):
    return [n for n, s in registry.keys.items() if n not in registry.retired and not variant_only(s, n) and not rigless_script(s, n)]


def capture_rest(registry):
    out = []
    for name in rest(registry):
        spec = registry.keys[name]
        if f16_check.has_capture(spec) and spec["kind"] not in ("script", "self-check", "ctest") and "clip" not in spec["kind"] and "@apple9" not in name:
            out.append(name)
    return out


# Closure attempt 7 (WP EXCL, decision 2): the backend keys capture_rest leaves out never ran under --family apple9 or --validate.
# A rig whose every renderer process runs without the validation layers on purpose cannot be a --validate run (f16_check
# backend_validation_problems refuses it as invalid: device sample 2026-12-06, activation-sequence and activation-hitch exit 6 with
# modes {'none': N}).  VALIDATION_STRIPPED maps a backend script to its strip-all rigs ("*": every rig):
#   f16_absence.sh            environment() strips MTL_DEBUG_LAYER / MTL_SHADER_VALIDATION from every run (tools/f16_absence.py:167-168).
#   f16_activation_gate.sh    environment() strips both unless debug_layer (tools/f16_activation_gate.py:125-131); only judge_overflow
#                             passes debug_layer=True (:606), so every other handler's rig strips all (judge_acceptance :573, the rest
#                             through run_engine).  activation-matrix@overflow keeps the API layer and stays.
#   f16_raster_toggle_check.sh  judge_activation runs tools/f16_activation_check.sh with ag.environment() (:96, the script unsets both
#                             itself, tools/f16_activation_check.sh:34); judge_deferral keeps the API layer (debug_layer=True, :149/:168/:200).
# A rig missing here fails loudly (exit 6) instead of dropping out silently; tools/test_f16_battery.py pins the lists to the handlers.
VALIDATION_STRIPPED = {
    "tools/f16_absence.sh": "*",
    "tools/f16_activation_gate.sh": ("sequence", "sequence-cold", "sequence-declared", "hitch", "hitch-declared", "toggle-acceptance",
                                     "matrix-apple9", "matrix-rt", "matrix-csm", "matrix-temporal", "matrix-atmosphere", "matrix-async",
                                     "matrix-transients",
                                     "order-grow"),   # OIT5's rig (judge_order_grow: warm_row + run_engine, no debug_layer): rebase onto b5b1e31b
    "tools/f16_raster_toggle_check.sh": ("activation",),
}


def validation_stripped(name, spec):
    """The key's backend runs every renderer process without the validation layers (VALIDATION_STRIPPED)."""
    rigs = VALIDATION_STRIPPED.get(spec.get("script"))
    return rigs == "*" or (rigs is not None and f16_check.script_rig(name, spec) in rigs)


def backend_rest(registry, validate=False):
    """The active script and self-check keys of the rest selector whose shape applies to row 19 (--family apple9) or, with `validate`,
    row 22: not a key that forces the family itself (`apple9` in its name), and under `validate` not a strip-all rig
    (validation_stripped)."""
    out = []
    for name in rest(registry):
        spec = registry.keys[name]
        backend = spec["kind"] == "script" or bool(spec.get("self_check"))
        if not backend or f16_check.key_state(registry, name) != "active" or "apple9" in name:
            continue
        if validate and validation_stripped(name, spec):
            continue
        out.append(name)
    return out


def rt_capture(spec):
    """The LAST `--rt` option of the key's capture command is `on` (its capture runs RT kernels)."""
    command = f16_check.capture_command("<bin>", spec, "<dir>")
    indexes = [i for i, word in enumerate(command) if word == "--rt"]
    return bool(indexes) and indexes[-1] + 1 < len(command) and command[indexes[-1] + 1] == "on"


def default_partition(registry, derived=DEFAULT_DERIVED_RIG_KEYS):
    capture = capture_rest(registry)
    variants = [n for n, s in registry.keys.items() if n not in registry.retired and variant_only(s, n)]
    plain, api, shader = split_validate(registry, Invocation(step_id="22.1", only=capture, validate=True))
    return {"18": [Invocation(step_id="18.1", only=[*rest(registry), *derived]), Invocation(step_id="18.2", only=variants, variant="overflow")],
            "19": [Invocation(step_id="19.1", only=capture, family="apple9")],
            "22": [plain, dataclasses.replace(api, step_id="22.2"), dataclasses.replace(shader, step_id="22.3")]}


def check_partition(registry, invocations):
    """Within one row the invocations with the same variant_suffix must have disjoint selections AFTER f16_check.expand."""
    seen = {}
    for inv in invocations:
        if inv.api_only or inv.shader_rt:   # both write their own {STEP} folder, never {CHECK}
            continue
        suffix = f16_check.variant_suffix(inv.variant, inv.signal, inv.family, inv.validate)
        try:
            expanded = f16_check.select(registry, list(inv.only))
        except f16_check.RegistryError as error:
            raise PlanError(f"{inv.step_id}: {error}") from error
        taken = seen.setdefault(suffix, {})
        for name in expanded:
            if name in taken:
                raise PlanError(f"{inv.step_id} and {taken[name]} both select {name} with the same variant suffix {suffix!r}: the runner refuses a non-empty folder")
            taken[name] = inv.step_id


# --- the manifest layer (brief 46a2): reader -----------------------------------------------------------------------------------------------
@dataclass
class Entry:
    """One entry of the `steps` list of a brief file, after the structure checks (B2)."""
    stem: str
    id: str
    cls: str
    anchor: str = ""
    why: str = ""
    row: int = None
    phase: str = "post"
    type: str = None
    spec: dict = field(default_factory=dict)   # the type's fields, normalised (outs parsed, defaults applied)
    marker: str = None
    required: bool = False
    cwd: str = None
    debug: bool = False
    owner: str = None
    check: dict = None
    by: str = None


@dataclass
class BriefDoc:
    stem: str
    sha: str = ""
    gates: dict = field(default_factory=dict)       # gate id -> {"class", "row", "marker", "required", "by", "why"}
    entries: list = field(default_factory=list)
    accepted: dict = None
    resolves: list = field(default_factory=list)
    step_count: int = 0                             # entries of the file's `steps` list, valid or not


@dataclass
class ManifestData:
    """What the reader found: structure checked, nothing resolved against brief texts or the registry."""
    path: pathlib.Path = None
    files: list = field(default_factory=list)
    briefs: dict = field(default_factory=dict)      # stem -> BriefDoc
    markers: dict = None                            # name -> {"commit", "source", "why"}; None while markers.json is absent
    owner: dict = None                              # id -> {"question", "answer", "rows"}
    pending: list = None                            # [{"id", "trigger", "what"}]
    rows: dict = None                               # {"invocations": {"18": [Invocation]}, "exclusions": {}, "automatic": {}}
    problems: list = field(default_factory=list)    # "<file>: <text>"
    unchecked: dict = field(default_factory=lambda: {"markers.json": 0, "owner.json": 0, "pending.json": 0})
    ids: dict = field(default_factory=dict)         # file id -> Entry

    def add(self, name, text):
        self.problems.append(f"{name}: {text}")


def _is_str(value):
    return isinstance(value, str) and bool(value.strip())


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_positive_int(value):
    return _is_int(value) and value > 0


def _is_positive_number(value):
    return _is_number(value) and value > 0


def _is_regex(value):
    try:
        re.compile(value)
    except (re.error, TypeError):
        return False
    return True


def _str_list(value):
    return isinstance(value, list) and bool(value) and all(_is_str(item) for item in value)


def _relative_path(value):
    return _is_str(value) and not value.startswith("/") and ".." not in value.split("/")


def _check_top(data, name, doc, required, allowed, schema):
    """The common top-level checks of a manifest file: an object, its schema, known keys, required keys."""
    if not isinstance(doc, dict):
        data.add(name, "not a JSON object")
        return False
    if doc.get("schema") != schema:
        data.add(name, f"schema {doc.get('schema')!r}, expected {schema!r}")
    for key in doc:
        if key not in allowed:
            data.add(name, f"unknown key {key!r}")
    for key in required:
        if key not in doc:
            data.add(name, f"missing key {key!r}")
    return True


def _check_item(data, name, label, item, required, optional=()):
    """An object with exactly the known keys (all `required` present); False when it is not an object."""
    if not isinstance(item, dict):
        data.add(name, f"{label}: not an object")
        return False
    for key in item:
        if key not in (*required, *optional):
            data.add(name, f"{label}: unknown key {key!r}")
    for key in required:
        if key not in item:
            data.add(name, f"{label}: missing key {key!r}")
    return True


def _read_markers(data, doc):
    name = "markers.json"
    if not _check_top(data, name, doc, ("schema", "markers"), ("schema", "markers"), SUPPORT_SCHEMAS[name]):
        return {}
    out = {}
    if not isinstance(doc.get("markers"), dict):
        if "markers" in doc:
            data.add(name, "markers is not an object")
        return out
    for marker, item in doc["markers"].items():
        label = f"marker {marker!r}"
        if not MARKER_NAME.match(marker):
            data.add(name, f"{label}: the name must match [A-Za-z0-9][A-Za-z0-9_-]*")
        if not _check_item(data, name, label, item, ("commit", "source", "why")):
            continue
        if not (isinstance(item.get("commit"), str) and HEX40.match(item["commit"])):
            data.add(name, f"{label}: commit must be 40 hex digits")
        found = MARKER_SOURCE.match(item.get("source")) if isinstance(item.get("source"), str) else None
        if not found:
            data.add(name, f"{label}: source must be 'branch f16-battery/<name>', 'first-parent <40 hex>' or 'commit <40 hex>'")
        elif found.group("branch") is not None and found.group("branch") != marker:
            data.add(name, f"{label}: a branch source is f16-battery/{marker}")
        if not _is_str(item.get("why")):
            data.add(name, f"{label}: why must be a non-empty text")
        out[marker] = {"commit": item.get("commit"), "source": item.get("source"), "why": item.get("why")}
    return out


def _read_owner(data, doc):
    name = "owner.json"
    if not _check_top(data, name, doc, ("schema", "items"), ("schema", "items"), SUPPORT_SCHEMAS[name]):
        return {}
    out = {}
    if not isinstance(doc.get("items"), dict):
        if "items" in doc:
            data.add(name, "items is not an object")
        return out
    for item_id, item in doc["items"].items():
        label = f"item {item_id!r}"
        if not OWNER_ID.match(item_id):
            data.add(name, f"{label}: the id must match [A-Za-z0-9][A-Za-z0-9_.-]*")
        if not _check_item(data, name, label, item, ("question", "answer", "rows")):
            continue
        if not _is_str(item.get("question")):
            data.add(name, f"{label}: question must be a non-empty text")
        if item.get("answer") is not None and not _is_str(item.get("answer")):
            data.add(name, f"{label}: answer must be null or a text")
        rows = item.get("rows")
        if not (isinstance(rows, list) and all(_is_int(r) and 0 <= r <= LAST_ROW for r in rows)):
            data.add(name, f"{label}: rows must be a list of rows 0-26")
        out[item_id] = {"question": item.get("question"), "answer": item.get("answer"), "rows": rows}
    return out


def _read_pending(data, doc):
    name = "pending.json"
    if not _check_top(data, name, doc, ("schema", "pending"), ("schema", "pending"), SUPPORT_SCHEMAS[name]):
        return []
    out, seen = [], set()
    if not isinstance(doc.get("pending"), list):
        if "pending" in doc:
            data.add(name, "pending is not a list")
        return out
    for index, item in enumerate(doc["pending"]):
        label = f"pending[{index}]"
        if not _check_item(data, name, label, item, ("id", "trigger", "what")):
            continue
        if not _is_str(item.get("id")):
            data.add(name, f"{label}: id must be a non-empty text")
            continue
        label = f"pending {item['id']!r}"
        if item["id"] in seen:
            data.add(name, f"{label}: duplicate id")
        seen.add(item["id"])
        if not _is_str(item.get("what")):
            data.add(name, f"{label}: what must be a non-empty text")
        trigger = item.get("trigger")
        if not isinstance(trigger, dict) or set(trigger) not in ({"file", "regex"}, {"merged"}):
            data.add(name, f"{label}: trigger must be {{file, regex}} or {{merged}}")
            continue
        if "merged" in trigger:
            if not (isinstance(trigger["merged"], str) and re.fullmatch(r"[0-9A-Za-z]+", trigger["merged"])):
                data.add(name, f"{label}: merged must name a brief id")
                continue
        else:
            if not _relative_path(trigger["file"]):
                data.add(name, f"{label}: file must be a repository-relative path")
            if not (_is_str(trigger["regex"]) and _is_regex(trigger["regex"])):
                data.add(name, f"{label}: regex does not compile")
        out.append({"id": item["id"], "trigger": dict(trigger), "what": item.get("what")})
    return out


def _read_invocation(data, name, row, index, raw):
    label = f"row{row}[{index}]"
    required, optional = INVOCATION_FIELDS
    if not _check_item(data, name, label, raw, required, optional):
        return None
    ok = True
    if not (isinstance(raw.get("id"), str) and re.fullmatch(rf"{row}\.[0-9]+", raw["id"])):
        data.add(name, f"{label}: id must be '{row}.<n>'")
        ok = False
    else:
        label = raw["id"]
    selector = None
    only = raw.get("only")
    if only in SELECTORS:
        selector, only = only, []
    elif not _str_list(only):
        data.add(name, f"{label}: only must be a list of keys or a selector ({' | '.join(SELECTORS)})")
        ok = False
    if "variant" in raw and raw["variant"] != "overflow":
        data.add(name, f"{label}: variant must be 'overflow'")
        ok = False
    if "signal" in raw and raw["signal"] not in f16_check.SIGNALS:
        data.add(name, f"{label}: unknown signal {raw['signal']!r}")
        ok = False
    if "extra" in raw and not (isinstance(raw["extra"], list) and all(_is_str(t) for t in raw["extra"])):
        data.add(name, f"{label}: extra must be a list of option tokens")
        ok = False
    if "validate" in raw and (not isinstance(raw["validate"], bool) or (row == "22" and raw["validate"] is not True)):
        data.add(name, f"{label}: validate must be a bool (true in row 22)")
        ok = False
    if "timeout" in raw and not _is_positive_int(raw["timeout"]):
        data.add(name, f"{label}: timeout must be a positive integer")
        ok = False
    if not _is_str(raw.get("why")):
        data.add(name, f"{label}: why must be a non-empty text")
        ok = False
    if not ok:
        return None
    return Invocation(step_id=raw["id"], only=list(only), variant=raw.get("variant"), family="apple9" if row == "19" else None,
                      validate=row == "22" or bool(raw.get("validate")), signal=raw.get("signal"), timeout=raw.get("timeout"),
                      extras=list(raw.get("extra", [])), selector=selector)


def _read_rows(data, doc):
    name = "rows.json"
    allowed = ("schema", *(f"row{r}" for r in ROWS_KEYS), "exclusions", "automatic", "o7_listed", "o7_binaries", "o7_controls",
               "o7_expected_reports")
    out = {"invocations": {}, "exclusions": {}, "automatic": {}, "o7_listed": {}, "o7_binaries": {}, "o7_controls": {}, "o7_expected_reports": {}}
    if not _check_top(data, name, doc, ("schema",), allowed, SUPPORT_SCHEMAS[name]):
        return out
    seen = set()
    for row in ROWS_KEYS:
        items = doc.get(f"row{row}")
        if items is None:
            continue
        if not isinstance(items, list):
            data.add(name, f"row{row} is not a list")
            continue
        invocations = [_read_invocation(data, name, row, index, raw) for index, raw in enumerate(items)]
        for inv in invocations:
            if inv is not None and inv.step_id in seen:
                data.add(name, f"{inv.step_id}: duplicate invocation id")
            if inv is not None:
                seen.add(inv.step_id)
        if sum(1 for inv in invocations if inv is not None and inv.selector) > 1:
            data.add(name, f"row{row}: more than one selector invocation (at most one of {' / '.join(SELECTORS)} per row)")
        out["invocations"][row] = [inv for inv in invocations if inv is not None]
    for kind in ("exclusions", "automatic"):
        block = doc.get(kind)
        if block is None:
            continue
        if not isinstance(block, dict):
            data.add(name, f"{kind} is not an object")
            continue
        for row, keys in block.items():
            if row not in ROWS_KEYS:
                data.add(name, f"{kind}: unknown row {row!r} (rows 18, 19, 22)")
            elif not (isinstance(keys, dict) and all(_is_str(why) for why in keys.values())):
                data.add(name, f"{kind}[{row}]: must map key names to a non-empty why")
            else:
                out[kind][row] = dict(keys)
    listed = doc.get("o7_listed")   # WP EXCL (owner method 1): a report 23.1 may class without an O7 twin, named, with its reason
    if listed is not None:
        if not isinstance(listed, dict):
            data.add(name, "o7_listed is not an object")
        else:
            for pattern, why in listed.items():
                if not (_is_str(pattern) and _is_str(why) and "\n" not in why):
                    data.add(name, f"o7_listed[{pattern!r}]: must map a report name pattern to a non-empty single-line why")
                elif not re.match(r"^(rows/\d\d/|f16-check/|build/f16-gate)", pattern):
                    data.add(name, f"o7_listed[{pattern!r}]: a report name starts with rows/NN/, f16-check/ or build/f16-gate (o7_report_name)")
                else:
                    out["o7_listed"][pattern] = why
    binaries = doc.get("o7_binaries")   # WP EXCL: binaries other than the HEAD builds, named, with the reason their runs get no O7 twin
    if binaries is not None:
        if not isinstance(binaries, dict):
            data.add(name, "o7_binaries is not an object")
        else:
            for pattern, why in binaries.items():
                if not (_is_str(pattern) and _is_str(why) and "\n" not in why):
                    data.add(name, f"o7_binaries[{pattern!r}]: must map a program name pattern to a non-empty single-line why")
                elif not pattern.endswith("/phosphor") or pattern.startswith("/"):
                    data.add(name, f"o7_binaries[{pattern!r}]: a program name relative to {{ROOT}} or {{OUT}} ending in /phosphor (o7_program_name)")
                else:
                    out["o7_binaries"][pattern] = why
    controls = doc.get("o7_controls")   # WP EXCL decision 2: a backend control whose O7 twin must stay O7-LATE (o7_expected)
    if controls is not None:
        if not isinstance(controls, dict):
            data.add(name, "o7_controls is not an object")
        else:
            for key, items in controls.items():
                good = _is_str(key) and isinstance(items, dict) and items and all(
                    _is_str(control) and isinstance(spec, dict) and spec.get("o7_expect") in O7_EXPECT
                    and set(spec) == ({"o7_expect", "why"} if spec["o7_expect"] == "none" else {"o7_expect", "late", "why"})
                    and _is_str(spec["why"]) and "\n" not in spec["why"] and (spec["o7_expect"] == "none" or _o7_pin_ok(spec["late"]))
                    for control, spec in items.items())
                if not good:
                    data.add(name, f"o7_controls[{key!r}]: must map control names to {{\"o7_expect\": \"late\", \"late\": "
                                   "{\"label\": a label, \"count\": a positive integer, \"frame\": \"T1+N\" or \"T1+applied-absent-frames\"}, "
                                   "\"why\": a non-empty single-line reason} or {\"o7_expect\": \"none\", \"why\": ...}")
                else:
                    out["o7_controls"][key] = {control: dict(spec) for control, spec in items.items()}
    expected = doc.get("o7_expected_reports")   # 7c 23.2 decision 5: a declared negative-control report whose command twin must stay LATE
    if expected is not None:
        if not isinstance(expected, dict):
            data.add(name, "o7_expected_reports is not an object")
        else:
            for pattern, spec in expected.items():
                good = (_is_str(pattern) and re.match(r"^(rows/\d\d/|f16-check/|build/f16-gate)", pattern) is not None and isinstance(spec, dict)
                        and set(spec) == {"o7_expect", "frames", "why"} and spec["o7_expect"] == "late" and isinstance(spec["frames"], list)
                        and spec["frames"] and all(type(f) is int and f >= O7_WINDOW for f in spec["frames"])
                        and spec["frames"] == sorted(set(spec["frames"])) and _is_str(spec["why"]) and "\n" not in spec["why"])
                if not good:
                    data.add(name, f"o7_expected_reports[{pattern!r}]: must map a report name pattern (rows/NN/, f16-check/, build/f16-gate) to "
                                   "{\"o7_expect\": \"late\", \"frames\": the sorted LATE frames (each >= the first-use window), \"why\": "
                                   "a non-empty single-line reason}")
                else:
                    out["o7_expected_reports"][pattern] = dict(spec)
    return out


def _o7_pin_ok(pin):
    """rows.json o7_controls' `late` pin (review 5, o7_pin_mismatch)."""
    return (isinstance(pin, dict) and set(pin) == {"label", "count", "frame"} and _is_str(pin["label"]) and type(pin["count"]) is int
            and pin["count"] > 0 and isinstance(pin["frame"], str) and O7_PIN_FRAME.fullmatch(pin["frame"]) is not None)


def _parse_out(value, field_name, fail):
    """`row18` | `step:<file id>` | `marker:<name>:<file id>` -> {"kind", "ref", "marker"} (None when malformed)."""
    if value == "row18":
        return {"kind": "row18"}
    if isinstance(value, str) and value.startswith("step:") and FILE_ID.match(value[5:]):
        return {"kind": "step", "ref": value[5:]}
    if isinstance(value, str) and value.startswith("marker:"):
        marker, _, ref = value[7:].partition(":")
        if MARKER_NAME.match(marker) and FILE_ID.match(ref):
            return {"kind": "marker", "marker": marker, "ref": ref}
    fail(f"{field_name} {value!r} is not row18, step:<file id> or marker:<name>:<file id>")
    return None


def _parse_side(side, raw, fail):
    if not isinstance(raw, dict):
        fail(f"{side} is not an object")
        return None
    bad = False
    for key in raw:
        if key not in ("out", "key", "suffix", "files"):
            fail(f"{side}: unknown key {key!r}")
            bad = True
    out = _parse_out(raw.get("out"), f"{side}.out", fail)
    if not _is_str(raw.get("key")):
        fail(f"{side}: key must be a key name")
        bad = True
    if "suffix" in raw and not isinstance(raw["suffix"], str):
        fail(f"{side}: suffix must be a text")
        bad = True
    files = raw.get("files")
    if not (isinstance(files, list) and files and all(_relative_path(f) for f in files)):
        fail(f"{side}: files must be a non-empty list of relative paths")
        bad = True
    if bad or out is None:
        return None
    return {"out": out, "key": raw["key"], "suffix": raw.get("suffix", ""), "files": list(files)}


def _shell_command(argv):
    words = argv[1:] if argv and argv[0] == "{LOCK}" else argv
    return len(words) >= 2 and _base(words[0]) in ("zsh", "bash") and words[1] == "-c"


def _regex_values(raw, key, fail):
    value = raw.get(key)
    items = [value] if isinstance(value, str) else value
    if not (isinstance(items, list) and items and all(_is_str(i) and _is_regex(i) for i in items)):
        fail(f"{key} must be a regex or a list of regexes")
        return None
    return value


def _parse_type(etype, raw, fail):
    """The normalised fields of a step type (B2 "Step types"); problems go to `fail`.  The f16-run values are the runner's own choices
    (tools/f16_check.py:816-823: --variant overflow, --family apple9, --signal one of SIGNALS, --extra TOKEN, --validate, --timeout)."""
    spec = {}
    if etype == "f16-run":
        if not _str_list(raw.get("only")):
            fail("only must be a non-empty list of keys")
        else:
            spec["only"] = list(raw["only"])
        for key, allowed in (("out", ("row18", "own")), ("expect", ("green", "red")), ("variant", ("overflow",)), ("family", ("apple9",)),
                             ("signal", f16_check.SIGNALS)):
            if key in raw and raw[key] not in allowed:
                fail(f"{key} {raw[key]!r} is not one of {', '.join(allowed) if len(allowed) < 4 else 'the runner signals'}")
            elif key in raw:
                spec[key] = raw[key]
        if "extra" in raw and not (isinstance(raw["extra"], list) and all(_is_str(t) for t in raw["extra"])):
            fail("extra must be a list of option tokens")
        elif "extra" in raw:
            spec["extra"] = list(raw["extra"])
        if "validate" in raw and not isinstance(raw["validate"], bool):
            fail("validate must be a bool")
        elif "validate" in raw:
            spec["validate"] = raw["validate"]
        if "timeout" in raw and not _is_positive_int(raw["timeout"]):
            fail("timeout must be a positive integer")
        elif "timeout" in raw:
            spec["timeout"] = raw["timeout"]
    elif etype == "compare-files":
        left, right = _parse_side("left", raw.get("left"), fail), _parse_side("right", raw.get("right"), fail)
        if left and right and len(left["files"]) != len(right["files"]):
            fail("left.files and right.files must pair up (same length)")
        elif left and right:
            spec.update(left=left, right=right)
    elif etype == "command":
        argv = raw.get("argv")
        if not _str_list(argv):
            fail("argv must be a non-empty list of words")
        else:
            spec["argv"] = list(argv)
            if _shell_command(argv) and "lock" not in raw:
                fail("a zsh -c / bash -c command needs `lock` (none | self | gpu_lock): its lock class cannot be derived")
            if not _shell_command(argv) and "lock" in raw:
                fail("`lock` is only for zsh -c / bash -c commands (the driver reads it nowhere else)")
        if "lock" in raw and raw["lock"] not in DECLARABLE_LOCKS:
            fail(f"lock {raw['lock']!r} is not one of {', '.join(DECLARABLE_LOCKS)}")
        elif "lock" in raw:
            spec["lock"] = raw["lock"]
        codes = raw.get("expect_exit")
        codes = [codes] if _is_int(codes) else codes
        if not (isinstance(codes, list) and codes and all(_is_int(c) for c in codes)):
            fail("expect_exit must be an int or a non-empty list of ints")
        else:
            spec["expect_exit"] = tuple(codes)
        if "env" in raw and not (isinstance(raw["env"], dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in raw["env"].items())):
            fail("env must map names to texts")
        elif "env" in raw:
            spec["env"] = dict(raw["env"])
        # decision D1 refined (2026-12-06): a shader-validated run without --pipeline-sync declares `async: true` with `async_why`
        if "async" in raw and raw["async"] is not True:
            fail("async must be true when present")
        elif ("async" in raw) != ("async_why" in raw):
            fail("async: true and async_why (why this shader-validated run has no --pipeline-sync) go together")
        elif "async" in raw and not (_is_str(raw["async_why"]) and "\n" not in raw["async_why"]):
            fail("async_why must be a non-empty single line")
        elif "async" in raw:
            spec.update({"async": True, "async_why": raw["async_why"]})
        # closure attempt 7 (WP D1): the script line that sets shader validation for an async step whose words do not (sv_script_problems)
        if "sv_script" in raw and not (_is_str(raw["sv_script"]) and re.fullmatch(r"tools/[\w./-]+\.(?:py|sh):[1-9][0-9]*", raw["sv_script"])):
            fail("sv_script must be `tools/<script>:<line>` (the line of the script that sets MTL_SHADER_VALIDATION=1)")
        elif "sv_script" in raw and "async" not in raw:
            fail("sv_script names the script of an async step (async: true, async_why): a synchronous script needs no declaration")
        elif "sv_script" in raw:
            spec["sv_script"] = raw["sv_script"]
        for key in ("expect_regex", "reject_regex"):
            if key in raw and (value := _regex_values(raw, key, fail)) is not None:
                spec[key] = value
        if "timeout" in raw and not _is_positive_int(raw["timeout"]):
            fail("timeout must be a positive integer")
        elif "timeout" in raw:
            spec["timeout"] = raw["timeout"]
        for key in ("disk_gib", "min_free_gib"):
            if key in raw and not _is_positive_number(raw[key]):
                fail(f"{key} must be a positive number")
            elif key in raw:
                spec[key] = raw[key]
    elif etype in ("log-check", "report-check"):
        out = _parse_out(raw.get("out"), "out", fail)
        if out is not None:
            spec["out"] = out
        if not _str_list(raw.get("keys")):
            fail("keys must be a non-empty list of keys")
        else:
            spec["keys"] = list(raw["keys"])
        if "suffix" in raw and not isinstance(raw["suffix"], str):
            fail("suffix must be a text")
        spec["suffix"] = raw.get("suffix", "") if isinstance(raw.get("suffix", ""), str) else ""
        if etype == "log-check":
            for key in ("require", "forbid"):
                if key in raw and not (isinstance(raw[key], list) and all(_is_str(r) and _is_regex(r) for r in raw[key])):
                    fail(f"{key} must be a list of regexes")
                spec[key] = list(raw[key]) if isinstance(raw.get(key), list) else []
            if not spec["require"] and not spec["forbid"]:
                fail("a log-check needs require and/or forbid")
        else:
            fields = raw.get("fields")
            if not (isinstance(fields, dict) and fields and all(_is_str(k) for k in fields)):
                fail("fields must map dotted report paths to values")
            else:
                spec["fields"] = dict(fields)
    elif etype == "gate":
        if not (isinstance(raw.get("ticket"), str) and f16_brief.TICKET.match(raw["ticket"])):
            fail("ticket must be a ticket id")
        else:
            spec["ticket"] = raw["ticket"]
        if not (_str_list(raw.get("gates")) and len(set(raw["gates"])) == len(raw["gates"])):
            fail("gates must be a non-empty list of distinct gate ids")
        else:
            spec["gates"] = list(raw["gates"])
    elif etype == "clip":
        for key in ("group", "subdir"):
            if not (_is_str(raw.get(key)) and (key == "group" or MARKER_NAME.match(raw[key]))):
                fail(f"{key} must be a name" + (" (letters, digits, - and _)" if key == "subdir" else ""))
            else:
                spec[key] = raw[key]
        if not _is_positive_int(raw.get("timeout")):
            fail("timeout must be a positive integer")
        else:
            spec["timeout"] = raw["timeout"]
        for key in ("min_free_gib", "disk_gib"):
            if key in raw and not _is_positive_number(raw[key]):
                fail(f"{key} must be a positive number")
            elif key in raw:
                spec[key] = raw[key]
        codes = raw.get("continue_exits")
        if not (isinstance(codes, list) and codes and all(_is_int(c) for c in codes)):
            fail("continue_exits must be a non-empty list of ints")
        else:
            spec["continue_exits"] = tuple(codes)
    elif etype == "patch-run":
        spec.update(_parse_patch_run(raw, fail))
    return spec


def _parse_patch_run(raw, fail):
    """The fields of a patch-run (contract .scratch/f16/closure-a7/patch-run-schema.md); the embedded `run` is parsed as its own type."""
    spec = {}
    patch = raw.get("patch")
    if not (_is_str(patch) and patch.startswith(PATCH_DIR) and patch.endswith(".patch") and _relative_path(patch) and ".." not in patch.split("/")):
        fail(f"patch must be a path {PATCH_DIR}<name>.patch")
    else:
        spec["patch"] = patch
    if not (isinstance(raw.get("patch_sha256"), str) and HEX64.match(raw["patch_sha256"])):
        fail("patch_sha256 must be 64 hex digits")
    else:
        spec["patch_sha256"] = raw["patch_sha256"]
    base = raw.get("base")
    if not (isinstance(base, str) and (base == "root" or MARKER_NAME.match(base))):
        fail("base must be 'root' or a marker name")
    else:
        spec["base"] = base
    if raw.get("expect") not in ("red", "green"):
        fail("expect must be 'red' or 'green'")
    else:
        spec["expect"] = raw["expect"]
    run = raw.get("run")
    if not (isinstance(run, dict) and run.get("type") in PATCH_RUN_TYPES):
        fail(f"run must be an object with type {' or '.join(PATCH_RUN_TYPES)}")
    else:
        required, optional = TYPE_FIELDS[run["type"]]
        for key in run:
            if key != "type" and key not in (*required, *optional):
                fail(f"run: unknown key {key!r} for type {run['type']}")
        for key in required:
            if key not in run:
                fail(f"run: missing key {key!r}")
        inner = _parse_type(run["type"], run, lambda text: fail(f"run: {text}"))
        if run["type"] == "f16-run" and run.get("out") != "own":
            fail("run: a patch-run's f16-run uses out 'own' only")
        if run["type"] == "f16-run" and run.get("validate"):
            fail("run: validate is not supported in a patch-run (run the validated keys on the root binary)")
        words = [*inner.get("argv", []), *inner.get("env", {}).values(), *inner.get("extra", [])]
        refused = sorted({name for word in words for name in TOKEN.findall(word)} & set(PATCH_REFUSED))
        if refused:
            fail(f"run: {', '.join('{' + n + '}' for n in refused)} refused in a patch-run (no Debug build or marker tree of a patch tree)")
        spec["run"] = dict(inner, type=run["type"])
    if "red_exit" in raw:
        codes = [raw["red_exit"]] if _is_int(raw["red_exit"]) else raw["red_exit"]
        if not (isinstance(codes, list) and codes and all(_is_int(c) and c not in NEVER_RED_EXITS and 0 < c < 128 for c in codes)):
            fail(f"red_exit must be an int or a list of ints in 1-127 other than {', '.join(map(str, NEVER_RED_EXITS))}")
        else:
            spec["red_exit"] = tuple(codes)
    if "red_regex" in raw and (value := _regex_values(raw, "red_regex", fail)) is not None:
        spec["red_regex"] = value
    if spec.get("expect") == "green" and ("red_exit" in raw or "red_regex" in raw):
        fail("red_exit / red_regex belong to expect 'red'")
    return spec


def _parse_check(raw, fail):
    if not (isinstance(raw, dict) and len(raw) == 1 and next(iter(raw)) in PREP_CHECKS):
        fail(f"check must have exactly one of {', '.join(PREP_CHECKS)}")
        return None
    key, value = next(iter(raw.items()))
    if key == "script_functions":
        if not _str_list(value):
            fail("script_functions must be a non-empty list of function names")
            return None
    elif not _is_str(value):
        fail(f"{key} must be a non-empty text")
        return None
    return {key: value if key != "script_functions" else list(value)}


def _parse_entry(data, name, stem, index, raw):
    """One step entry; None when it has any problem (every problem is recorded)."""
    label = raw["id"] if isinstance(raw, dict) and _is_str(raw.get("id")) else f"steps[{index}]"
    before = len(data.problems)

    def fail(text):
        data.add(name, f"{label}: {text}")

    if not isinstance(raw, dict):
        fail("not an object")
        return None
    cls = raw.get("class")
    if cls not in ENTRY_CLASSES:
        fail(f"unknown class {cls!r}")
        return None
    required, optional = CLASS_FIELDS[cls]
    etype = raw.get("type")
    if etype is not None and etype not in TYPE_FIELDS:
        fail(f"unknown type {etype!r}")
        return None
    type_required, type_optional = TYPE_FIELDS[etype] if etype is not None else ((), ())
    allowed = {"id", "anchor", "class", "why", *required, *optional, *type_required, *type_optional}
    for key in raw:
        if key not in allowed:
            fail(f"unknown key {key!r}")
    for key in ("id", "anchor", "why", *required, *type_required):
        if key not in raw:
            fail(f"missing key {key!r}")
    found = FILE_ID.match(raw["id"]) if isinstance(raw.get("id"), str) else None
    if not found or found.group(1) != stem:
        fail(f"id {raw.get('id')!r} is not '{stem}.<label>' (letters, digits, - and _ in the label)")
    if "anchor" in raw and not _is_str(raw["anchor"]):
        fail("anchor must be a non-empty text")
    if "why" in raw and (not _is_str(raw["why"]) or "\n" in raw["why"] or "\r" in raw["why"]):
        fail("why must be a non-empty single line")
    row = raw.get("row")
    if "row" in raw and not (_is_int(row) and FIRST_ROW <= row <= LAST_ROW):
        fail(f"row {row!r} is not a row 1-26")
    phase = raw.get("phase", "post")
    if phase not in PHASES:
        fail(f"unknown phase {phase!r}")
    elif phase == "pre" and row == 1:
        fail("phase pre is not allowed in row 1 (the root does not exist before 1.1)")
    if cls == "owner" and etype is not None and "row" not in raw:
        fail("an owner entry with a type needs a row")
    if cls == "marker" and etype == "clip":
        fail("a clip is never a marker step")
    if etype == "patch-run" and cls not in ("step", "owner"):
        fail("a patch-run is a step (its base names the marker; it is never a marker step)")
    if "owner" in raw and not (isinstance(raw["owner"], str) and OWNER_ID.match(raw["owner"])):
        fail("owner must be an owner item id")
    if "marker" in raw and not (isinstance(raw["marker"], str) and MARKER_NAME.match(raw["marker"])):
        fail("marker must be a marker name")
    if "required" in raw and not isinstance(raw["required"], bool):
        fail("required must be a bool")
    if "cwd" in raw and raw["cwd"] not in ("root", "marker"):
        fail("cwd must be 'root' or 'marker'")
    if "debug" in raw and not isinstance(raw["debug"], bool):
        fail("debug must be a bool")
    if "by" in raw and not _is_str(raw["by"]):
        fail("by must be a non-empty text")
    check = _parse_check(raw["check"], fail) if cls == "prep" and "check" in raw else None
    spec = _parse_type(etype, raw, fail) if etype is not None else {}
    if cls == "marker" and etype == "f16-run" and raw.get("out") != "own":
        fail("a marker f16-run uses out 'own' only")
    if len(data.problems) != before:
        return None
    return Entry(stem=stem, id=raw["id"], cls=cls, anchor=raw["anchor"], why=raw["why"], row=raw.get("row"), phase=phase, type=etype, spec=spec,
                 marker=raw.get("marker"), required=raw.get("required", False), cwd=raw.get("cwd"), debug=raw.get("debug", False), owner=raw.get("owner"),
                 check=check, by=raw.get("by"))


def _read_gates(data, name, raw):
    out = {}
    if not isinstance(raw, dict):
        if raw is not None:
            data.add(name, "gates is not an object")
        return out
    for gid, item in raw.items():
        label = f"gates[{gid!r}]"
        if not isinstance(item, dict) or item.get("class") not in GATE_CLASSES:
            data.add(name, f"{label}: unknown class {item.get('class') if isinstance(item, dict) else item!r}")
            continue
        required, optional = GATE_FIELDS[item["class"]]
        before = len(data.problems)
        _check_item(data, name, label, item, ("class", "why", *required), optional)
        if "row" in item and not (_is_int(item["row"]) and FIRST_ROW <= item["row"] <= LAST_ROW):
            data.add(name, f"{label}: row {item['row']!r} is not a row 1-26")
        if "marker" in item and not (isinstance(item["marker"], str) and MARKER_NAME.match(item["marker"])):
            data.add(name, f"{label}: marker must be a marker name")
        if "required" in item and not isinstance(item["required"], bool):
            data.add(name, f"{label}: required must be a bool")
        if "by" in item and not _is_str(item["by"]):
            data.add(name, f"{label}: by must be a non-empty text")
        if not _is_str(item.get("why")) or "\n" in str(item.get("why")):
            data.add(name, f"{label}: why must be a non-empty single line")
        if item["class"] in ("gate", "marker") and not GATE_STEP_ID.match(gid):
            data.add(name, f"{label}: a gate that makes a step needs an id of letters, digits, - and _")
        if len(data.problems) == before:
            out[gid] = dict(item)
    return out


def _read_brief(data, name, stem, doc):
    allowed = ("schema", "brief", "procedure_sha256", "gates", "steps", "accepted_changes", "resolves")
    if not _check_top(data, name, doc, ("schema", "brief", "procedure_sha256", "gates", "steps"), allowed, SCHEMA_BRIEF):
        return None
    brief = BriefDoc(stem=stem)
    if "brief" in doc and doc["brief"] != stem:
        data.add(name, f"brief {doc['brief']!r} is not the file stem {stem!r}")
    if "procedure_sha256" in doc:
        if not (isinstance(doc["procedure_sha256"], str) and HEX64.match(doc["procedure_sha256"])):
            data.add(name, "procedure_sha256 must be 64 hex digits")
        else:
            brief.sha = doc["procedure_sha256"]
    brief.gates = _read_gates(data, name, doc.get("gates"))
    steps = doc.get("steps")
    if "steps" in doc and not isinstance(steps, list):
        data.add(name, "steps is not a list")
        steps = []
    for index, raw in enumerate(steps or []):
        entry = _parse_entry(data, name, stem, index, raw)
        if entry is not None:
            brief.entries.append(entry)
    brief.step_count = len(steps or [])
    accepted = doc.get("accepted_changes")
    if accepted is not None:
        if not _check_item(data, name, "accepted_changes", accepted, ("row", "scenarios", "ticket", "why")):
            pass
        elif accepted.get("row") != 8 or not _str_list(accepted.get("scenarios")) or not _is_str(accepted.get("ticket")) or not _is_str(accepted.get("why")):
            data.add(name, "accepted_changes must be {row: 8, scenarios: [...], ticket: text, why: text}")
        else:
            brief.accepted = dict(accepted)
    resolves = doc.get("resolves")
    if resolves is not None:
        if not _str_list(resolves):
            data.add(name, "resolves must be a list of pending ids")
        else:
            brief.resolves = list(resolves)
    return brief


def _reference(data, name, label, kind, item, known, absent_file, lenient):
    """A reference to a marker, an owner item or a pending id: counted when its support file is absent in per-brief mode."""
    if known is None:
        if lenient:
            data.unchecked[absent_file] += 1
        else:
            data.add(name, f"{label}: {kind} {item!r} is used but {absent_file} is absent")
    elif item not in known:
        data.add(name, f"{label}: unknown {kind} {item!r}" if kind != "pending id" else f"{label}: resolves unknown pending id {item!r}")


def _outs(entry):
    spec = entry.spec
    if entry.type == "compare-files":
        return [("left.out", spec["left"]["out"]), ("right.out", spec["right"]["out"])]
    if entry.type in ("log-check", "report-check"):
        return [("out", spec["out"])]
    return []


def _resolve_out(data, name, label, field_name, out, lenient):
    if out["kind"] == "row18":
        return
    target = data.ids.get(out["ref"])
    if target is None:
        if lenient and out["ref"].split(".")[0] not in data.briefs:
            out["id"] = None   # the referenced brief's file is not read in per-brief mode: nothing to check
            return
        data.add(name, f"{label}: {field_name}: unknown file id {out['ref']!r}")
    elif target.cls not in ("step", "marker", "owner") or target.type is None:
        data.add(name, f"{label}: {field_name}: {out['ref']} is not a step that runs")
    elif out["kind"] == "marker" and not (target.cls == "marker" and target.marker == out["marker"]):
        data.add(name, f"{label}: {field_name}: {out['ref']} is not a marker step of marker {out['marker']}")
    elif field_name in ("left.out", "right.out") and target.type == "command" and target.spec.get("async"):
        data.add(name, f"{label}: {field_name}: {out['ref']} is an async step (shader-validated without --pipeline-sync, decision D1): its "
                       f"outputs depend on compile timing and are never compared")
    else:
        out["id"] = f"{target.row}.{target.id}"


IMAGE_FILE = re.compile(r"\.(?:png|pfm|exr)\b", re.IGNORECASE)
IMAGE_COMPARE = re.compile(r"(?:^|[\s;&|(/])(?:cmp|image_diff|[\w-]*_compare\.py)(?:\s|$)")   # an identity / image judge
STEP_OF_REF = re.compile(r"\{STEP of (\d+)\.([^{}]+)\}(\S*)")   # row, file id, the path that follows


def _texts(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)


def _async_image_uses(data, name, entry):
    """Decision D1 refined: no entry reads an image file of an async step (`{STEP of <row>.<id>}/...png|pfm|exr`) or runs an image
    judge (cmp / image_diff / *_compare.py) in a text that names an async step's folder, and an async step compares no image itself."""
    texts = list(_texts(entry.spec))
    if entry.type == "command" and entry.spec.get("async") and any(IMAGE_COMPARE.search(t) and IMAGE_FILE.search(t) for t in texts):
        data.add(name, f"{entry.id}: an async step (decision D1) compares images itself")
    for text in texts:
        for found in STEP_OF_REF.finditer(text):
            target = data.ids.get(found.group(2))
            if target is None or not (target.type == "command" and target.spec.get("async")) or str(target.row) != found.group(1):
                continue
            if IMAGE_FILE.search(found.group(3)):
                data.add(name, f"{entry.id}: reads the image {found.group(3)!r} of the async step {target.id} (decision D1: shader-validated "
                               f"without --pipeline-sync, its images depend on compile timing and are never compared)")
            elif IMAGE_COMPARE.search(text):
                data.add(name, f"{entry.id}: runs an image judge in a command that reads the async step {target.id} (decision D1: "
                               f"shader-validated without --pipeline-sync, its images depend on compile timing and are never compared)")


def _cross_check(data, lenient):
    pending_ids = None if data.pending is None else {p["id"] for p in data.pending}
    owner_ids = None if data.owner is None else set(data.owner)
    marker_names = None if data.markers is None else set(data.markers)
    for stem in sorted(data.briefs):
        for entry in data.briefs[stem].entries:
            if entry.id in data.ids:
                data.add(f"{stem}.json", f"{entry.id}: duplicate step id (also in {data.ids[entry.id].stem}.json)")
            else:
                data.ids[entry.id] = entry
    for stem in sorted(data.briefs):
        name, doc = f"{stem}.json", data.briefs[stem]
        for entry in doc.entries:
            if entry.marker:
                _reference(data, name, entry.id, "marker", entry.marker, marker_names, "markers.json", lenient)
            if entry.type == "patch-run" and entry.spec.get("base", "root") != "root":
                _reference(data, name, entry.id, "marker", entry.spec["base"], marker_names, "markers.json", lenient)
            if entry.owner:
                _reference(data, name, entry.id, "owner id", entry.owner, owner_ids, "owner.json", lenient)
            for field_name, out in _outs(entry):
                _resolve_out(data, name, entry.id, field_name, out, lenient)
            if entry.type is not None:
                _async_image_uses(data, name, entry)
        for gid, item in doc.gates.items():
            if item.get("marker"):
                _reference(data, name, f"gates[{gid!r}]", "marker", item["marker"], marker_names, "markers.json", lenient)
        for pid in doc.resolves:
            _reference(data, name, "resolves", "pending id", pid, pending_ids, "pending.json", lenient)


def read_manifest_folder(path, only=None):
    """Read and structure-check every file of a manifest folder (`only` = the brief ids to read in per-brief mode, whose references to
    an absent support file are counted instead of reported)."""
    data = ManifestData(path=pathlib.Path(path))
    lenient = only is not None
    if not data.path.is_dir():
        if data.path.exists():
            data.add(data.path.name, "not a directory")
        return data
    support, briefs = [], []
    for name in sorted(os.listdir(data.path)):
        found = BRIEF_FILE.match(name)
        if (data.path / name).is_dir():
            if not lenient and name != "patches":   # closure round: tools/f16_battery/patches/ holds the patch-run patches
                data.add(name, "unexpected folder in the manifest folder")
        elif name in SUPPORT_SCHEMAS:
            support.append(name)
        elif found:
            if not lenient or found.group(1) in only:
                briefs.append(name)
        elif not lenient:
            data.add(name, "unknown file name (a manifest folder holds <brief>.json, markers.json, rows.json, pending.json and owner.json)")
    docs = {}
    for name in [*support, *briefs]:
        try:
            docs[name] = json.loads((data.path / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            data.add(name, f"not readable JSON ({error})")
    data.files = sorted(docs)
    if "markers.json" in docs:
        data.markers = _read_markers(data, docs["markers.json"])
    if "owner.json" in docs:
        data.owner = _read_owner(data, docs["owner.json"])
    if "pending.json" in docs:
        data.pending = _read_pending(data, docs["pending.json"])
    if "rows.json" in docs:
        data.rows = _read_rows(data, docs["rows.json"])
    for name in briefs:
        if name in docs:
            stem = BRIEF_FILE.match(name).group(1)
            brief = _read_brief(data, name, stem, docs[name])
            if brief is not None:
                data.briefs[stem] = brief
    _cross_check(data, lenient)
    return data


# --- the manifest layer: procedure text, merged briefs, pending triggers, Steps ----------------------------------------------------------
def procedure_text(path):
    """B2 "Procedure text rule": from the first `## Orchestrator procedure` line (else the first line that starts with `Orchestrator procedure
    (not yours)`) up to the next `## ` line or the f16-brief fence, every line right-stripped, joined with a newline; empty without a start line."""
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if PROCEDURE_START.match(line)), None)
    if start is None:
        start = next((i for i, line in enumerate(lines) if line.startswith(PROCEDURE_START_PARAGRAPH)), None)
    if start is None:
        return ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if PROCEDURE_END.match(lines[index]) or lines[index].startswith(BRIEF_FENCE):
            end = index
            break
    return "\n".join(line.rstrip() for line in lines[start:end])


def _procedure_sha256(path):
    return hashlib.sha256(procedure_text(path).encode("utf-8")).hexdigest()


def merged_briefs(briefs_dir):
    """The merged briefs, sorted: `<id>.md` and `<id>-report.md` both exist and the id does not start with 46 (ticket 46 is the battery itself, R3),
    plus each closure brief of CLOSURE_BRIEFS whose `<id>.md` exists (generated by tools/f16_closure_merge.py; it has no report)."""
    folder = pathlib.Path(briefs_dir)
    found = []
    for report in folder.glob("*-report.md"):
        brief = report.name[:-len("-report.md")]
        if brief and not brief.startswith("46") and (folder / f"{brief}.md").is_file():
            found.append(brief)
    found += [brief for brief in CLOSURE_BRIEFS if (folder / f"{brief}.md").is_file()]
    return sorted(found)


def _fired(repo, pending, briefs_dir):
    """{pending id: the file or brief that fired it}: a `file` trigger fires when the file exists and the regex matches (re.M), a `merged` one when the brief is merged."""
    merged = set(merged_briefs(briefs_dir))
    fired = {}
    for item in pending:
        trigger = item["trigger"]
        if "merged" in trigger:
            if trigger["merged"] in merged:
                fired[item["id"]] = trigger["merged"]
        else:
            target = pathlib.Path(repo) / trigger["file"]
            if target.is_file() and re.search(trigger["regex"], target.read_text(errors="replace"), re.M):
                fired[item["id"]] = trigger["file"]
    return fired


def fired_pending(repo, pending_doc, briefs_dir=None):
    """The ids of a pending.json document whose trigger fires (B2 `pending.json`)."""
    briefs_dir = pathlib.Path(briefs_dir) if briefs_dir is not None else pathlib.Path(repo) / ".scratch" / "f16" / "briefs"
    return set(_fired(repo, pending_doc.get("pending", []), briefs_dir))


def manifest_folder(command, repo, out):
    """B4 (R9): `plan` reads `<repo>/tools/f16_battery`; `run` the battery root's copy once `{O}/root` exists, else the phase copy (row 0 runs before 1.1 creates the root)."""
    repo, out = pathlib.Path(repo), pathlib.Path(out)
    if command == "run" and (out / "root").exists():
        return out / "root" / "tools" / "f16_battery"
    return repo / "tools" / "f16_battery"


def _entry_common(entry):
    return {"marker": entry.marker, "owner": entry.owner, "source": f"{entry.stem}.json:{entry.id}"}


def entry_step(entry):
    """The Step of a manual or typed entry, with the executor id `<row>.<file id>` (R10).  A validate f16-run and a clip are `composite`
    Steps that Battery.hook expands (they need the registry or the state of the attempts)."""
    name = f"{entry.stem}: {entry.why}"
    common = _entry_common(entry)
    if entry.cls == "manual":
        row = entry.row if entry.row is not None else MANUAL_DEFAULT_ROW
        return Step(id=f"{row}.{entry.id}", row=row, name=name, kind="manual", owner=entry.owner, source=common["source"])
    eid, etype, spec = f"{entry.row}.{entry.id}", entry.type, entry.spec
    cwd = "{MROOT}" if entry.cwd == "marker" else "{ROOT}"
    flags = {"debug": entry.debug} if entry.marker else {}
    if etype == "f16-run":
        inv = Invocation(step_id=eid, only=list(spec["only"]), variant=spec.get("variant"), family=spec.get("family"), validate=bool(spec.get("validate")),
                         signal=spec.get("signal"), timeout=spec.get("timeout"), extras=list(spec.get("extra", [])))
        token = "{CHECK}" if spec["out"] == "row18" else "{STEP}"
        binary = "{MBIN}" if entry.marker else "{BIN}"
        timeout = TIMEOUT_ROW18 if spec["out"] == "row18" else DEFAULT_TIMEOUT
        args = dict(flags, type="f16-run", inv=inv, out=spec["out"], out_token=token, expect=spec["expect"], binary=binary)
        if inv.validate:
            return Step(id=eid, row=entry.row, name=name, kind="composite", args=dict(args, composite="f16-run"), timeout=timeout, cwd=cwd, **common)
        return command_step(eid, name, _check_step(None, inv, entry.row, token, spec["expect"], binary), timeout=timeout, cwd=cwd, args=args, **common)
    if etype == "command":
        return command_step(eid, name, spec["argv"], env=dict(spec.get("env", {})), cwd=cwd, expect_exit=spec["expect_exit"], expect_regex=spec.get("expect_regex"),
                            reject_regex=spec.get("reject_regex"), timeout=spec.get("timeout", DEFAULT_TIMEOUT), disk_gib=spec.get("disk_gib"),
                            min_free_gib=spec.get("min_free_gib"), declared_lock=spec.get("lock"),
                            args=dict(flags, type="command", **({"async": True} if spec.get("async") else {}),
                                      **({"sv_script": spec["sv_script"]} if spec.get("sv_script") else {})), **common)
    if etype == "gate":
        argv = ["python3", "-I", "{ROOT}/tools/f16_gates.py", "--ticket", spec["ticket"]]
        for gid in spec["gates"]:
            argv += ["--only", gid]
        argv += ["--repo", "{MROOT}" if entry.marker else "{ROOT}", "--out", "{STEP}/gates"]
        return command_step(eid, name, argv, cwd=cwd, args=dict(flags, type="gate"), **common)
    if etype == "clip":
        return Step(id=eid, row=entry.row, name=name, kind="composite", args=dict(spec, composite="clip", type="clip"), timeout=TIMEOUT_ROW18, cwd=cwd, **common)
    if etype == "patch-run":
        return Step(id=eid, row=entry.row, name=name, kind="composite", args=dict(spec, composite="patch-run", type="patch-run"),
                    timeout=spec["run"].get("timeout", DEFAULT_TIMEOUT), **common)
    uses_check = any(out["kind"] == "row18" for _, out in _outs(entry))
    return builtin_step(eid, name, etype, args={**flags, **spec, "type": etype, "uses_check": uses_check}, **common)


def gate_map_step(stem, gid, item):
    """The step of a gates-map entry of class gate / marker: one gate of the brief through tools/f16_gates.py in its row (post phase)."""
    marker = item.get("marker")
    argv = ["python3", "-I", "{ROOT}/tools/f16_gates.py", "--ticket", stem, "--only", gid, "--repo", "{MROOT}" if marker else "{ROOT}", "--out", "{STEP}/gates"]
    return command_step(f"{item['row']}.{stem}.{gid}", f"{stem}: gate {gid}", argv, cwd="{MROOT}" if marker else "{ROOT}", marker=marker,
                        source=f"{stem}.json:gates/{gid}", args={"type": "gate"})


def prep_step(entry):
    return builtin_step(f"0.3.{entry.id}", f"{entry.stem}: {entry.why}", "prep", args={"type": "prep", "check": entry.check}, owner=entry.owner,
                        source=f"{entry.stem}.json:{entry.id}")


def build_manifest(data):
    """The in-memory Manifest of a folder that read without problems (B2 "In-memory form")."""
    steps, prep, coverage, accepted = {}, [], [], {}
    flags = {name: {"required": False, "debug": False} for name in (data.markers or {})}
    for stem in sorted(data.briefs):
        doc = data.briefs[stem]
        for entry in doc.entries:
            if entry.cls == "prep":
                prep.append(prep_step(entry))
            elif entry.cls in ("row", "none", "merge-time", "superseded") or (entry.cls == "owner" and entry.type is None):
                coverage.append((stem, entry.id, entry.cls, entry.why))
            else:
                step = entry_step(entry)
                steps.setdefault((step.row, entry.phase), []).append(step)
            if entry.cls == "marker" and entry.marker in flags:
                flags[entry.marker]["required"] |= entry.required
                flags[entry.marker]["debug"] |= entry.debug
            if entry.type == "patch-run" and entry.spec["base"] in flags:   # {BASE_BIN} names the built marker
                flags[entry.spec["base"]]["required"] = True
        for gid, item in doc.gates.items():
            if item["class"] in ("gate", "marker"):
                steps.setdefault((item["row"], "post"), []).append(gate_map_step(stem, gid, item))
                if item["class"] == "marker" and item["marker"] in flags:
                    flags[item["marker"]]["required"] |= item["required"]
            else:
                coverage.append((stem, gid, item["class"], item["why"]))
        if doc.accepted:
            accepted.update({scenario: doc.accepted["ticket"] for scenario in doc.accepted["scenarios"]})
    rows = data.rows or {"invocations": {}, "exclusions": {}, "automatic": {}, "o7_listed": {}, "o7_binaries": {}, "o7_controls": {},
                         "o7_expected_reports": {}}
    markers = data.markers or {}
    specs = {name: {"commit": m["commit"], "source": m["source"], "required": flags[name]["required"], "debug": flags[name]["debug"]}
             for name, m in markers.items()}
    return Manifest(steps=steps, markers=tuple(markers), partition={row: list(invs) for row, invs in rows["invocations"].items() if invs},
                    exclusions={row: dict(keys) for row, keys in rows["exclusions"].items()},
                    owner_answers={item: values["answer"] for item, values in (data.owner or {}).items()}, accepted_changes={"8": accepted} if accepted else {},
                    files=tuple(data.files), marker_specs=specs, prep=tuple(prep), coverage=tuple(coverage),
                    o7_listed=dict(rows.get("o7_listed") or {}), o7_binaries=dict(rows.get("o7_binaries") or {}),
                    o7_controls=dict(rows.get("o7_controls") or {}),
                    o7_expected_reports=dict(rows.get("o7_expected_reports") or {}))


# --- the manifest layer: partitions and the composite steps ---------------------------------------------------------------------------
def _capture_eligible(spec, name):
    """The filters `capture_rest` applies after `rest` (A6a): a capture, not a script / self-check / ctest key, no clip, no @apple9."""
    return f16_check.has_capture(spec) and spec["kind"] not in ("script", "self-check", "ctest") and "clip" not in spec["kind"] and "@apple9" not in name


def automatic_keys(registry):
    """B2 `automatic`: per row exactly the keys 46a's selectors drop by rule that the row would otherwise select."""
    live = [name for name in registry.keys if name not in registry.retired]
    row18 = [n for n in live if rigless_script(registry.keys[n], n) or variant_only(registry.keys[n], n)]
    capture = [n for n in live if variant_only(registry.keys[n], n) and _capture_eligible(registry.keys[n], n)]
    return {"18": row18, "19": capture, "22": capture}


def _spec_of(registry, name):
    """The spec of a key or of a derived rig key (`<script key>/rig=NAME`), without registering anything."""
    if name in registry.keys:
        return registry.keys[name]
    base, separator, rig = name.partition("/rig=")
    if separator and rig and base in registry.keys:
        return dict(registry.keys[base], rig=rig)
    return None


def _runs_rt(registry, name):
    spec = _spec_of(registry, name)
    return spec is not None and spec.get("scene") is not None and rt_capture(spec)


def split_validate(registry, inv):
    """A `validate` invocation split by rt_capture (review F20): the non-RT part with --validate, the RT part API-layer only (`<id>.api`)
    and, since decision D1 (2026-12-06: the F15 rule "shader validation only where no RT kernel runs" is lifted; F15's corpus, chess and
    reactive checks and F9-K1 run RT under shader validation), the same RT part under API + shader validation (`<id>.sv`, --validate, its
    own {STEP} folder).  The `.api` part stays: its folders are what earlier steps read (19b.c12).  A key whose validated capture would
    lack --pipeline-sync (a key that omits it by design, ticket 31a's held frames) is never shader-validated: it runs in the `.api` part."""
    flagless = {n for n in inv.only if validate_flag_problems(registry, dataclasses.replace(inv, only=[n], validate=True))}
    non_rt = [n for n in inv.only if not _runs_rt(registry, n) and n not in flagless]
    rt = [n for n in inv.only if _runs_rt(registry, n) and n not in flagless]
    api = [n for n in inv.only if _runs_rt(registry, n) or n in flagless]
    return (dataclasses.replace(inv, only=non_rt, validate=True, api_only=False, shader_rt=False),
            dataclasses.replace(inv, step_id=f"{inv.step_id}.api", only=api, validate=False, api_only=True, shader_rt=False),
            dataclasses.replace(inv, step_id=f"{inv.step_id}.sv", only=rt, validate=True, api_only=False, shader_rt=True))


def _validate_suffix(inv):
    """The folder suffix f16_check gives the keys of a --validate invocation (variant_suffix, tools/f16_check.py)."""
    return f16_check.variant_suffix(inv.variant, inv.signal, inv.family, True)


def validate_flag_problems(registry, inv):
    """Decision D1: a shader-validated renderer run needs --no-pipeline-archive (Metal rejects archive lookups under shader validation)
    AND --pipeline-sync.  The keys of a `--validate` invocation whose capture command (with f16_check's VALIDATE_ARGS and the invocation's
    extras) lacks one of them; keys without a capture of their own (scripts, self-checks, ctest) are not judged here."""
    if not inv.validate:
        return []
    problems = []
    for name in inv.only:
        spec = _spec_of(registry, name)
        if spec is None or not f16_check.has_capture(spec):
            continue
        command = f16_check.capture_command("<bin>", spec, "<dir>", inv.variant, inv.signal, inv.family,
                                            [*inv.extras, *f16_check.VALIDATE_ARGS])
        missing = [flag for flag in SHADER_VALIDATION_FLAGS if flag not in command]
        if missing:
            problems.append(f"{name}: shader-validated capture without {' and '.join(missing)} (decision D1)")
    return problems


def resolve_partitions(registry, partition=None, exclusions=None):
    """{"18": [...], "19": [...], "22": [...]}: the rows.json invocations with their selectors resolved, else 46a's defaults (B2 `rows.json`).
    `rest` / `capture-rest` are computed FIRST, before any `select` registers a derived rig key; a selector is that list minus the EXPANDED
    selections of the row's other invocations with the same variant suffix, minus the row's exclusions."""
    partition, exclusions = partition or {}, exclusions or {}
    # a derived rig key (`<script key>/rig=NAME`, registered by an earlier select) is never part of a selector: the manifest names them (46a3's 18.3)
    selectors = {"rest": [n for n in rest(registry) if "/rig=" not in n], "capture-rest": capture_rest(registry)}
    for validate in (False, True):  # WP EXCL decision 2: the capture keys and the backend keys of rows 19 / 22 (backend_rest)
        selectors[BACKEND_SELECTOR + ("@validate" if validate else "")] = [
            *selectors["capture-rest"], *(n for n in backend_rest(registry, validate) if "/rig=" not in n)]
    defaults = default_partition(registry)
    scratch = None
    resolved = {}
    for row in ROWS_KEYS:
        invocations = partition.get(row)
        if not invocations:
            resolved[row] = defaults[row]
            continue
        scratch = scratch or copy.deepcopy(registry)
        taken = {}
        for inv in invocations:
            if inv.selector is None:
                try:
                    names = f16_check.select(scratch, list(inv.only))
                except f16_check.RegistryError as error:
                    raise PlanError(f"{inv.step_id}: {error}") from error
                taken.setdefault(f16_check.variant_suffix(inv.variant, inv.signal, inv.family, inv.validate), set()).update(names)
        excluded = set(exclusions.get(row, {}))
        out = []
        for inv in invocations:
            if inv.selector is not None:
                suffix = f16_check.variant_suffix(inv.variant, inv.signal, inv.family, inv.validate)
                inv = dataclasses.replace(inv, only=[n for n in selectors[inv.selector + ("@validate" if inv.validate and inv.selector == BACKEND_SELECTOR else "")] if n not in taken.get(suffix, ()) and n not in excluded])
            out.append(inv)
        resolved[row] = [part for inv in out for part in split_validate(registry, inv)] if row == "22" else out
    return resolved


def f16_run_parts(step, registry):
    """The plan items of a composite f16-run with `validate: true`: `<id>` (non-RT keys, --validate) and `<id>.api` (RT keys, API layer only)."""
    args = step.args
    items = []
    for part in split_validate(registry, args["inv"]):
        if not part.only:
            items.append(f"# {part.step_id} skipped: no selected keys")
            continue
        own = part.api_only or part.shader_rt
        argv = _check_step(None, part, step.row, "{STEP}" if own else args["out_token"], args["expect"], args["binary"])
        post = []
        if part.api_only:
            argv = ["env", "MTL_DEBUG_LAYER=1", "MTL_DEBUG_LAYER_WARNING_MODE=nslog", *argv]
            post = [("api-validation", {"keys": list(part.only)}, False)]
        elif part.shader_rt:
            post = [("validation-count", {"keys": list(part.only), "suffix": _validate_suffix(part)}, True)]
        items.append(dataclasses.replace(step, id=part.step_id, kind="command", argv=argv, post=post,
                                         args=dict(args, composite=None, inv=part, out="own" if own else args["out"])))
    return items


def clip_run_steps(step):
    """A clip entry: the battery pause of ticket 46's orchestrator note, then the clip runner (review F13 / F14; R12: the free-space bound is checked by
    run_step on the step that carries it).  The runner's options are those of tools/f16_clip_check.py:271-277 (--binary, --run, --only, --out, --timeout)."""
    a = step.args
    pause = command_step(f"{step.id}.pause", f"battery pause before {step.name}", ["python3", "-I", "{PHASE}/tools/battery_pause.py", *CLIP_PAUSE_ARGS],
                         source=step.source)
    run = command_step(step.id, step.name, ["{U}", "tools/f16_clip_check.py", "--binary", "{BIN}", "--run", "--only", a["group"], "--out", f"{{CHECK}}/{a['subdir']}",
                                            "--timeout", str(a["timeout"])],
                       timeout=TIMEOUT_ROW18, expect_exit=tuple(a["continue_exits"]), min_free_gib=a["min_free_gib"], disk_gib=a.get("disk_gib"), owner=step.owner,
                       source=step.source, args={"type": "clip", "group": a["group"], "subdir": a["subdir"]})
    return [pause, run]


def patch_folder(phase, commit, patch_sha):
    return pathlib.Path(phase) / PATCH_CACHE / f"{commit[:12]}-{patch_sha[:12]}"


def patch_run_steps(step, ctx, commit):
    """A patch-run entry (closure round): `<id>.build` (builtin patch-tree: the cached tree, else built now in a slot) and `<id>` (the embedded
    run, {ROOT} {B} {BIN} = the patch tree, {BASE_ROOT} {BASE_BIN} = the unpatched base, cwd the patch tree; judged red or green)."""
    a = step.args
    tree = patch_folder(ctx.phase, commit, a["patch_sha256"]) / "root"
    base_root = ctx.root if a["base"] == "root" else ctx.out / "markers" / a["base"] / "root"
    common = {"owner": step.owner, "source": step.source}
    build = builtin_step(f"{step.id}.build", f"{step.name}: patch tree", "patch-tree",
                         args={"patch": a["patch"], "patch_sha256": a["patch_sha256"], "commit": commit, "base": a["base"],
                               "base_marker": None if a["base"] == "root" else a["base"]}, **common)
    run = a["run"]
    flags = {"type": "patch-run", "patch_root": str(tree), "base_root": str(base_root), "commit": commit, "patch_sha256": a["patch_sha256"],
             "expect": a["expect"], "run_type": run["type"], "red_exit": a.get("red_exit"), "red_regex": a.get("red_regex"),
             "base_marker": None if a["base"] == "root" else a["base"]}
    ready = [("patch-tree-ready", {"tree": str(tree), "commit": commit, "patch_sha256": a["patch_sha256"]}, False)]
    if run["type"] == "command":
        flags.update({key: run[key] for key in ("async", "sv_script") if run.get(key)})   # decision D1 (shader_validation_problems, sv_script_problems)
        item = command_step(step.id, step.name, run["argv"], env=dict(run.get("env", {})), cwd="{ROOT}", expect_exit=run["expect_exit"],
                            expect_regex=run.get("expect_regex"), reject_regex=run.get("reject_regex"), timeout=run.get("timeout", DEFAULT_TIMEOUT),
                            declared_lock=run.get("lock"), disk_gib=run.get("disk_gib"), min_free_gib=run.get("min_free_gib"), args=flags, pre=ready,
                            **common)
    else:
        inv = Invocation(step_id=step.id, only=list(run["only"]), variant=run.get("variant"), family=run.get("family"), signal=run.get("signal"),
                         timeout=run.get("timeout"), extras=list(run.get("extra", [])))
        item = command_step(step.id, step.name, _check_step(None, inv, step.row, "{STEP}", run["expect"]), cwd="{ROOT}", timeout=DEFAULT_TIMEOUT,
                            args=dict(flags, inv=inv, out="own"), pre=ready, **common)
    return [build, item]


def judge_red(step, argv, code, text, owner_answers):
    """A patch-run with expect red: PASS when the run does NOT meet its own criterion for the stated reason -- the exit is in red_exit (default:
    f16-run 1, f16_check's unexpected result; command: any exit outside expect_exit, never 2 4 124 126 127, a signal or >= 128) and every
    red_regex matches.  BUSY stays BUSY; a crash, a timeout or a usage error is never a red."""
    if is_busy(argv, code, text) or hold_busy(step.hold, code, text):
        return "BUSY"
    a = step.args
    if a.get("red_exit"):
        ok = code in tuple(a["red_exit"])
    elif a.get("run_type") == "f16-run":
        ok = code == 1
    else:
        ok = code not in tuple(step.expect_exit) and code not in NEVER_RED_EXITS and 0 < code < 128
    ok = ok and all(re.search(r, text, re.M) for r in _regexes(a.get("red_regex")))
    if not ok:
        return "FAIL"
    return "OPEN-OWNER" if step.owner and owner_answers.get(step.owner) is None else "PASS"


# --- the manifest layer: check-manifest ---------------------------------------------------------------------------------------------------
class _Report:
    def __init__(self):
        self.lines, self.problems = [], []

    def problem(self, text):
        self.problems.append(text)
        self.lines.append(text)

    def info(self, text):
        self.lines.append(text)

    def finish(self, success):
        self.lines.append(f"manifest: {len(self.problems)} problems" if self.problems else success)
        return self.problems, self.lines


def _hash_line(stem, text):
    return f"{stem}: procedure sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _rt_on(argv):
    return any(word == "--rt=on" or (word == "--rt" and index + 1 < len(argv) and argv[index + 1] == "on") for index, word in enumerate(argv))


_RENDERER_WORD = re.compile(r"(?:^|\s)(?:\{BIN\}|\{MBIN\}|\{BASE_BIN\}|\S*/phosphor)(?:\s|$)")


def shader_validation_problems(step):
    """Decision D1 (2026-12-06, refined the same day): shader validation is allowed with RT kernels, but a command that runs the renderer
    under MTL_SHADER_VALIDATION=1 (the step's env, an `env NAME=value` word or an assignment inside a zsh -c string) must pass
    --no-pipeline-archive (Metal rejects archive lookups under shader validation) and --pipeline-sync, unless the step declares
    `async: true` (with `async_why`): a run that asserts deferred-frame counts, never images (without --pipeline-sync the images depend
    on compile timing; check-manifest refuses an image comparison on an async step's outputs).  A step whose shader validation is set
    inside the script it runs names that script's line in `sv_script` (verified by sv_script_problems, which also checks the script)."""
    words = [*step.argv]
    text = " ".join(words)
    validated = step.env.get("MTL_SHADER_VALIDATION") == "1" or re.search(r"(?:^|[\s;&|(])MTL_SHADER_VALIDATION=1(?:\s|$)", text) is not None
    renderer = _RENDERER_WORD.search(text) is not None
    asynchronous = bool(step.args.get("async"))

    def has(flag):
        return flag in words or re.search(rf"(?:^|\s){re.escape(flag)}(?:\s|$|;)", text) is not None

    if asynchronous and not (validated and renderer) and not step.args.get("sv_script"):
        return ["async: true on a step that runs no shader-validated renderer (it only lifts decision D1's --pipeline-sync rule; a script that "
                "sets shader validation itself is named in `sv_script`)"]
    if asynchronous and has("--pipeline-sync"):
        return ["async: true on a run with --pipeline-sync (an async run compiles in the background: drop one of the two)"]
    if not validated or not renderer:
        return []
    required = ("--no-pipeline-archive",) if asynchronous else SHADER_VALIDATION_FLAGS
    missing = [flag for flag in required if not has(flag)]
    return [f"MTL_SHADER_VALIDATION=1 renderer run without {' and '.join(missing)} (decision D1: archive lookups are rejected under shader "
            f"validation; without --pipeline-sync the images depend on compile timing: a run that compares no image declares `async: true` "
            f"with `async_why`)"] if missing else []


# --- decision D1 inside the scripts a step runs (closure attempt 7, WP D1) ---------------------------------------------------------------
# shader_validation_problems reads a step's own words, so a script that sets MTL_SHADER_VALIDATION=1 for the renderer processes it starts was
# invisible to it (attempt-7 audit: f13_f14_check.py, f7_f8_check.py, f9_check.py, f6_check.sh and f15_reactive_check.py ran shader-validated
# renderers without --pipeline-sync; visual_check.sh, f16_apple9.sh and f15_clip_check.py without --no-pipeline-archive).  sv_script_problems
# reads the scripts a step runs -- the tools/ paths in its words, then every tools/ script or sibling module those name in code (shell lines
# outside comments; Python imports and string constants outside docstrings; the driver itself is never followed), transitively -- and finds
# the code lines that set shader validation (shell: `MTL_SHADER_VALIDATION=1` outside a comment; Python: a dict entry, keyword argument,
# subscript assignment or setdefault of "1", an "MTL_SHADER_VALIDATION=1" argv word, or a use of an imported module's validation dict other
# than a key test).  Not seen: a shell command held in a Python string (`zsh -c "MTL_SHADER_VALIDATION=1 ..."`) and a Python launch without
# the flags in a script whose code holds them elsewhere (the launch-level test is the shell scripts'; `sites` binds each Python entry to a
# reviewed count).  Every such script is an SV_SCRIPTS entry, verified against its code:
#   sites        how many code lines set it (a new or removed site fails until the entry is reviewed);
#   async_when   True (every shader-validated launch of the script is asynchronous) or a regex over the step's words selecting the script's
#                asynchronous branch (--no-pipeline-archive, no --pipeline-sync).  A step that selects it declares `async: true`, `async_why`
#                and `sv_script: "<path>:<line of a site>"`, and the script's code runs no image judge (an async run's images depend on
#                compile timing).  A step that does not select it must not declare async for that script;
#   refuse_when  [regex, reason]: a mode of the script the rule forbids (shader validation without --pipeline-sync in a run that compares images);
#   flags_from   the imported modules whose code builds the script's renderer command (their flags count as the script's).
# The script's code holds --no-pipeline-archive, and --pipeline-sync unless every launch is asynchronous; in a shell script every renderer launch
# on a site's logical line, or every call of a wrapper function defined on it ("$@"), carries those flags itself.  A marker step whose cwd is the
# marker tree runs that tree's copy of a script: the scan reads the phase tree's copy (the steps of the closure manifest run the root's).
SV_SCRIPTS = {
    "tools/f13_f14_check.py": {"sites": 1, "why": "every full-validation case gets --no-pipeline-archive --pipeline-sync; daynight-r1 / -r2 run API-only"},
    "tools/f7_f8_check.py": {"sites": 1, "why": "run(validation=True) appends --no-pipeline-archive --pipeline-sync"},
    "tools/f9_check.py": {"sites": 1, "why": "the common command carries --no-pipeline-archive --pipeline-sync"},
    "tools/f6_check.sh": {"sites": 1, "why": "val() wraps the overflow and switch + resize runs, each with both flags"},
    "tools/f15_reactive_check.py": {"sites": 1, "why": "every case carries --no-pipeline-archive --pipeline-sync"},
    "tools/visual_check.sh": {"sites": 1, "why": "every bench run carries --pipeline-sync --no-pipeline-archive"},
    "tools/f16_apple9.sh": {"sites": 1, "why": "the non-RT scenarios run shader-validated with --no-pipeline-archive and scenario_args' --pipeline-sync",
                            "refuse_when": [r"(?:^|\s)NO_SYNC=1(?:\s|$)", "NO_SYNC=1 drops --pipeline-sync from shader-validated runs whose images the "
                                                                         "script compares (native vs apple9)"]},
    "tools/f15_clip_check.py": {"sites": 1, "why": "every clip and adapt case carries --pipeline-sync --no-pipeline-archive"},
    "tools/f15_chess_validate.py": {"sites": 1, "flags_from": ["tools/f15_chess_check.py"],
                                    "why": "f15_chess_check.command_flags' --pipeline-sync, validation_command appends --no-pipeline-archive"},
    "tools/f15_corpus.py": {"sites": 1, "why": "capture_command: --pipeline-sync always, --no-pipeline-archive with validation (the only VALIDATION_ENV runs)"},
    "tools/f15_unlit_gi_check.py": {"sites": 1, "why": "capture(validation=True): --pipeline-sync and --no-pipeline-archive"},
    "tools/f16_backend_validation.py": {"sites": 1, "why": "f16_check.VALIDATE_ENV runs, each with FLAGS (--no-pipeline-archive --pipeline-sync)"},
    "tools/f16_corpus.py": {"sites": 3, "why": "the validate columns pass validation=True to f15_corpus.capture_command (--pipeline-sync, --no-pipeline-archive)"},
    "tools/f16_check.py": {"sites": 1, "why": "--validate: validation_command adds --pipeline-sync, VALIDATE_ARGS --no-pipeline-archive; a key without "
                                              "--pipeline-sync declares async / async_why in the key registry (validate_flag_problems)"},
    "tools/f16_csm_check.py": {"sites": 1, "why": "every run carries --pipeline-sync --no-pipeline-archive"},
    "tools/f16_forward_path_check.py": {"sites": 1, "why": "every run carries --pipeline-sync --no-pipeline-archive"},
    "tools/f16_o7_sweep.py": {"sites": 1, "why": "--validate: adapt() adds --no-pipeline-archive and --pipeline-sync"},
    "tools/f16_lag_resets.py": {"sites": 1, "async_when": r"(?:^|\s)epoch(?:\s|$)",
                                "why": "COMMON carries --no-pipeline-archive, SYNC every rig but epoch (--debug-hot-reload is refused under --pipeline-sync)"},
    "tools/hot_reload_check.sh": {"sites": 3, "async_when": True,
                                  "why": "every shader-validated run hot-reloads (--debug-hot-reload / --shader-dir, refused under --pipeline-sync): "
                                         "--no-pipeline-archive only"},
    "tools/f16_battery/patches/run_controls.py": {"sites": 1, "why": "22.15a2.c3's api+shader arm carries --pipeline-sync --no-pipeline-archive"},
}
_SV_SHELL_SITE = re.compile(r"(?:^|[\s(;&|])MTL_SHADER_VALIDATION=1(?=[\s);&|]|$)")
_SV_SCRIPT_TOKEN = re.compile(r"(?<![\w.-])([\w./${}:-]*?)([A-Za-z0-9_][\w.-]*\.(?:py|sh))(?![\w.-])")
_SV_SHELL_RENDERER = re.compile(r'"\$app"|\$app\b|\$\{app\}|\$\{?B\}?(?=[\s"]|$)|\S*/phosphor(?=[\s"]|$)')
_SV_IMAGE_JUDGE = re.compile(r"image_diff|pfm_diff|_compare\.py|Image\.open|read_pfm|\bcmp\b[^\n]*\.(?:png|pfm|exr)\b")
_SV_STEP_SCRIPT = re.compile(r"(?:^|/)(tools/[\w./-]+?\.(?:py|sh))$")
_SV_SCAN_CACHE = {}
SV_SCAN_DRIVER = "tools/f16_battery.py"


@dataclass
class _ScriptScan:
    sites: list            # 1-based lines that set MTL_SHADER_VALIDATION=1 (Python: also a use of an imported module's validation dict)
    refs: set              # repo-relative paths of the tools/ scripts and modules the code names or imports (what it may run)
    flags: set             # the D1 flags the code holds (Python: with those of the modules whose validation dict it uses)
    launches: list         # shell: (line, logical text) of every renderer launch on a site's logical line or through a wrapper defined there
    image_judge: bool      # the code runs an image judge


def _script_ref(repo, script_dir, prefix, name):
    """The repo-relative path of a script or module a script names, or None (outside tools/ or absent)."""
    tools = (repo / "tools").resolve()
    candidates = []
    if "tools/" in prefix:
        candidates.append(repo / (prefix[prefix.rfind("tools/"):] + name))
    candidates += [script_dir / name, tools / name]
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.is_file() and (resolved == tools or tools in resolved.parents):
            return str(resolved.relative_to(repo.resolve()))
    return None


def _python_code(text):
    """(tree, code): the parsed module and its source without docstrings or comments (ast.unparse)."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
    return tree, ast.unparse(tree)


def _one(node):
    return isinstance(node, ast.Constant) and str(node.value) == "1"


def _sv_dict(node):
    return isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "MTL_SHADER_VALIDATION" and _one(v)
                                              for k, v in zip(node.keys, node.values))


def _python_module(repo, rel):
    """(validation dict names bound at module level, D1 flags of its code) of a tools/ module, cached."""
    key = ("module", str((pathlib.Path(repo) / rel).resolve()))
    if key not in _SV_SCAN_CACHE:
        try:
            tree, code = _python_code((pathlib.Path(repo) / rel).read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError, ValueError):
            _SV_SCAN_CACHE[key] = (set(), set())
        else:
            names = {t.id for node in tree.body if isinstance(node, ast.Assign) and _sv_dict(node.value) for t in node.targets if isinstance(t, ast.Name)}
            _SV_SCAN_CACHE[key] = (names, {f for f in SHADER_VALIDATION_FLAGS if f in code})
    return _SV_SCAN_CACHE[key]


def _scan_python(repo, path, text):
    tree, code = _python_code(text)
    sites, refs, flags = set(), set(), {f for f in SHADER_VALIDATION_FLAGS if f in code}
    modules, names = {}, {}          # alias -> module rel; from-imported name -> (module rel, name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (rel := _script_ref(repo, path.parent, "", alias.name.split(".")[0] + ".py")):
                    modules[alias.asname or alias.name.split(".")[0]] = rel
                    refs.add(rel)
        elif isinstance(node, ast.ImportFrom) and node.module and (rel := _script_ref(repo, path.parent, "", node.module.split(".")[0] + ".py")):
            refs.add(rel)
            for alias in node.names:
                names[alias.asname or alias.name] = (rel, alias.name)
    # a validation dict read only for its keys (`k not in X`, `for k in X`) removes the layers: not a site
    reads = {id(c) for node in ast.walk(tree) if isinstance(node, ast.Compare) for c in node.comparators}
    reads |= {id(node.iter) for node in ast.walk(tree) if isinstance(node, (ast.For, ast.comprehension))}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            sites |= {k.lineno for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and k.value == "MTL_SHADER_VALIDATION" and _one(v)}
        elif isinstance(node, ast.keyword) and node.arg == "MTL_SHADER_VALIDATION" and _one(node.value):
            sites.add(node.value.lineno)
        elif isinstance(node, ast.Assign) and _one(node.value):
            sites |= {t.lineno for t in node.targets if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                      and t.slice.value == "MTL_SHADER_VALIDATION"}
        elif (isinstance(node, ast.Call) and len(node.args) == 2 and isinstance(node.args[0], ast.Constant)
              and node.args[0].value == "MTL_SHADER_VALIDATION" and _one(node.args[1])):
            sites.add(node.lineno)                          # environ.setdefault("MTL_SHADER_VALIDATION", "1")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "MTL_SHADER_VALIDATION=1":
                sites.add(node.lineno)                      # an `env` argv word (a message only quotes it inside longer text)
            for prefix, name in _SV_SCRIPT_TOKEN.findall(node.value):
                if (ref := _script_ref(repo, path.parent, prefix, name)) and ref != str(path.resolve().relative_to(repo.resolve())):
                    refs.add(ref)
        used = None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
            used = (modules[node.value.id], node.attr)
        elif isinstance(node, ast.Name) and node.id in names:
            used = names[node.id]
        if used and id(node) not in reads:
            constants, module_flags = _python_module(repo, used[0])
            if used[1] in constants:
                sites.add(node.lineno)
                flags |= module_flags
    # the driver names every tool as data (lock tables, row builders): a module that imports it for a constant runs none of them
    return _ScriptScan(sorted(sites), refs - {SV_SCAN_DRIVER}, flags, [], _SV_IMAGE_JUDGE.search(code) is not None)


def _scan_shell(repo, path, text):
    lines = text.splitlines()
    code = [not line.lstrip().startswith("#") for line in lines]
    refs, flags = set(), set()
    own = str(path.resolve().relative_to(repo.resolve()))
    for index, line in enumerate(lines):
        if not code[index]:
            continue
        for prefix, name in _SV_SCRIPT_TOKEN.findall(line):
            if (ref := _script_ref(repo, path.parent, prefix, name)) and ref != own:
                refs.add(ref)
        flags |= {f for f in SHADER_VALIDATION_FLAGS if f in line}

    def logical(index):
        start = end = index
        while start > 0 and lines[start - 1].rstrip().endswith("\\"):
            start -= 1
        while end < len(lines) - 1 and lines[end].rstrip().endswith("\\"):
            end += 1
        return start, " ".join(lines[start:end + 1])

    sites, launches = [], []
    for index, line in enumerate(lines):
        if not (code[index] and _SV_SHELL_SITE.search(line)):
            continue
        sites.append(index + 1)
        start, whole = logical(index)
        wrapper = re.match(r"\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)", lines[start]) if '"$@"' in whole else None
        if wrapper:
            call = re.compile(rf"(?:^|[;&|{{(]|\bthen|\bdo|\belse)\s*{re.escape(wrapper.group(1))}(?=\s)")
            seen = set()
            for other in range(len(lines)):
                begin, statement = logical(other)
                if code[other] and begin != start and begin not in seen and call.search(statement):
                    seen.add(begin)
                    launches.append((begin + 1, statement))
        elif _SV_SHELL_RENDERER.search(whole):
            launches.append((start + 1, whole))
    judge = any(code[i] and _SV_IMAGE_JUDGE.search(line) for i, line in enumerate(lines))
    return _ScriptScan(sites, refs, flags, launches, judge)


def scan_script(repo, rel):
    """The _ScriptScan of the repo-relative script `rel` (cached by path, size and mtime)."""
    path = pathlib.Path(repo) / rel
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _SV_SCAN_CACHE:
        text = path.read_text(encoding="utf-8", errors="replace")
        python = rel.endswith(".py") or text.startswith("#!") and "python" in text.splitlines()[0]
        _SV_SCAN_CACHE[key] = _scan_python(pathlib.Path(repo), path, text) if python else _scan_shell(pathlib.Path(repo), path, text)
    return _SV_SCAN_CACHE[key]


def step_scripts(repo, words):
    """Every repo-relative tools/ script a step's words run, with what those scripts name in code, transitively."""
    repo = pathlib.Path(repo)
    todo = []
    for word in words:
        for token in re.split(r"[\s;&|()'\"]+", word):
            found = _SV_STEP_SCRIPT.search(token)
            if found and (repo / found.group(1)).is_file():
                todo.append(found.group(1))
    seen = set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        try:
            todo += sorted(scan_script(repo, rel).refs - seen)
        except (OSError, SyntaxError, ValueError):
            continue
    return sorted(seen)


def sv_registry_problems(repo, rel, entry, scan):
    """What the code of one SV_SCRIPTS entry contradicts (empty: the entry holds)."""
    always = entry.get("async_when") is True
    problems = []
    if len(scan.sites) != entry["sites"]:
        problems.append(f"{rel}: {len(scan.sites)} code line(s) set MTL_SHADER_VALIDATION=1 (lines {', '.join(map(str, scan.sites)) or '-'}), "
                        f"SV_SCRIPTS records {entry['sites']}: review how the new launches carry the D1 flags")
    needed = ("--no-pipeline-archive",) if always else SHADER_VALIDATION_FLAGS
    flags = set(scan.flags)
    for module in entry.get("flags_from", ()):
        if module not in scan.refs:
            problems.append(f"{rel}: flags_from {module}, which its code does not import or name")
        else:
            flags |= _python_module(repo, module)[1]
    missing = [flag for flag in needed if flag not in flags]
    if missing:
        problems.append(f"{rel}: sets MTL_SHADER_VALIDATION=1 (line {scan.sites[0] if scan.sites else '-'}) and its code holds no {' and no '.join(missing)} "
                        f"(decision D1)")
    for line, launch in scan.launches:
        absent = [flag for flag in needed if not re.search(rf"(?:^|[\s'\"]){re.escape(flag)}(?=[\s'\"\\;]|$)", launch)]
        if absent:
            problems.append(f"{rel}:{line}: a shader-validated renderer launch without {' and '.join(absent)} (decision D1)")
    if entry.get("async_when") and scan.image_judge:
        problems.append(f"{rel}: has an asynchronous branch (no --pipeline-sync) and runs an image judge (decision D1: an async run's images depend "
                        f"on compile timing)")
    return problems


def sv_script_problems(step, repo, registry=None):
    """Decision D1 for the scripts a command step runs (the SV_SCRIPTS rules above, or `registry`); empty when the step and its scripts hold it."""
    repo, registry = pathlib.Path(repo), SV_SCRIPTS if registry is None else registry
    words = [*step.argv, *(f"{k}={v}" for k, v in step.env.items())]
    text = " ".join(words)
    declared = step.args.get("sv_script")
    asynchronous = bool(step.args.get("async"))
    problems, selected, sites = [], [], {}
    for rel in step_scripts(repo, words):
        try:
            scan = scan_script(repo, rel)
        except (OSError, SyntaxError, ValueError) as error:
            problems.append(f"{rel}: unreadable for the D1 scan ({error})")
            continue
        entry = registry.get(rel)
        if entry is None:
            if scan.sites:
                problems.append(f"{rel}:{scan.sites[0]} sets MTL_SHADER_VALIDATION=1 for the processes it starts and is not in SV_SCRIPTS "
                                f"(decision D1: register how its launches carry --no-pipeline-archive and --pipeline-sync)")
            continue
        sites[rel] = scan.sites
        problems += sv_registry_problems(repo, rel, entry, scan)
        if entry.get("refuse_when") and re.search(entry["refuse_when"][0], text):
            problems.append(f"{rel}: {entry['refuse_when'][1]} (decision D1)")
        branch = entry.get("async_when")
        if branch is True or (isinstance(branch, str) and re.search(branch, text)):
            selected.append(rel)
    if declared is not None:
        path, _, line = declared.rpartition(":")
        if path not in sites:
            problems.append(f"sv_script {declared}: the step runs no SV_SCRIPTS script {path!r}")
        elif not line.isdigit() or int(line) not in sites[path]:
            problems.append(f"sv_script {declared}: line {line} of {path} does not set MTL_SHADER_VALIDATION=1 (sites: "
                            f"{', '.join(map(str, sites[path])) or '-'})")
        elif path not in selected:
            problems.append(f"sv_script {declared}: the step runs {path}'s synchronous launches (--pipeline-sync): drop async / sv_script")
    for rel in selected:
        if not (asynchronous and declared is not None and declared.rpartition(":")[0] == rel):
            problems.append(f"runs the asynchronous branch of {rel} (shader validation at {rel}:{sites[rel][0] if sites[rel] else '-'}, no "
                            f"--pipeline-sync: {registry[rel]['why']}): declare `async: true`, `async_why` and `sv_script: \"{rel}:<line>\"` (decision D1)")
    return problems


def _entry_keys(entry):
    spec = entry.spec
    if entry.type == "f16-run":
        return spec["only"]
    if entry.type == "compare-files":
        return [spec["left"]["key"], spec["right"]["key"]]
    return spec["keys"] if entry.type in ("log-check", "report-check") else []


class _ManifestCheck:
    """The rules of B3 that need a brief text, the registry or the other files."""

    def __init__(self, repo, briefs_dir, registry, report, manifest_dir=None):
        self.repo, self.briefs_dir, self.registry, self.report = repo, briefs_dir, registry, report
        self.manifest_dir = pathlib.Path(manifest_dir) if manifest_dir is not None else repo / "tools" / "f16_battery"
        self.scratch = copy.deepcopy(registry)           # f16_check.select registers derived rig keys: it mutates
        self.context_out = repo / CHECK_MANIFEST_SCRATCH  # never created: {SHA}, {CHECK} and {STEP of X} stay literal
        self.step_ids = {}
        self.invocations = []                             # the f16-run invocations that write {CHECK}

    def key_ok(self, where, name):
        try:
            f16_check.select(self.scratch, [name])
        except f16_check.RegistryError as error:
            self.report.problem(f"{where}: unknown key {name!r} ({error})")

    def read_ticket(self, ticket):
        path = self.briefs_dir / f"{ticket}.md"
        try:
            return f16_brief.parse_text(path.read_text(encoding="utf-8"))
        except (OSError, f16_brief.BriefError) as error:
            raise PlanError(f"cannot read the brief of ticket {ticket}: {error}") from error

    def static_steps(self, step):
        if step.kind != "composite":
            return [step]
        if step.args["composite"] == "f16-run":
            return [item for item in f16_run_parts(step, self.registry) if isinstance(item, Step)]
        if step.args["composite"] == "patch-run":
            return patch_run_steps(step, Context(self.context_out, self.repo), "0" * 40)
        return clip_run_steps(step)

    def validate(self, where, step):
        for item in self.static_steps(step):
            if item.id in self.step_ids:
                self.report.problem(f"{where}: executor id {item.id} is also produced by {self.step_ids[item.id]}")
            self.step_ids[item.id] = where
            if item.args.get("out") == "row18" and item.args.get("inv") is not None:
                self.invocations.append(item.args["inv"])
            if item.kind != "command":
                continue
            names = {name for word in (*item.argv, *item.env.values(), item.cwd) for name in TOKEN.findall(word)}
            clean = True
            for name in sorted(names & set(PLACEHOLDER_MARKER)):
                if item.marker is None:
                    self.report.problem(f"{where}: marker placeholder {{{name}}} in a step that is not a marker step")
                    clean = False
                elif name == "MDEBUG" and not item.args.get("debug"):
                    self.report.problem(f"{where}: {{MDEBUG}} needs `debug: true` on the step")
            for problem in shader_validation_problems(item):   # decision D1 replaces "no MTL_SHADER_VALIDATION with --rt on"
                self.report.problem(f"{where}: {problem}")
            for problem in sv_script_problems(item, self.repo):   # decision D1 inside the scripts the step runs (closure attempt 7, WP D1)
                self.report.problem(f"{where}: {problem}")
            timing = [tool for tool in TIMING_TOOLS if any(tool in word for word in item.argv)]
            if timing and item.row != 24:   # closure round: timing runs last, on a quiet machine (row 24 is its own invocation)
                self.report.problem(f"{where}: {', '.join(timing)} outside row 24 (timing tools run only in the row-24 invocation)")
            if item.args.get("inv") is not None:
                for problem in validate_flag_problems(self.registry, item.args["inv"]):
                    self.report.problem(f"{where}: {problem}")
            if not clean:
                continue
            context = Context(self.context_out, self.repo, None, item.marker, patch_root=item.args.get("patch_root"), base_root=item.args.get("base_root"))
            try:
                argv = expand_argv(item.argv, context, item.id, None, False, None)
                for value in (*item.env.values(), item.cwd):
                    expand_text(value, context, item.id, None, False, None)
                validate_step(dataclasses.replace(item, argv=argv), read_brief=self.read_ticket)
            except UsageError as error:
                self.report.problem(f"{where}: {error}")

    def check_brief(self, stem, doc):
        name = f"{stem}.json"
        path = self.briefs_dir / f"{stem}.md"
        text = procedure_text(path)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if doc.sha and doc.sha != sha:
            self.report.problem(f"{name}: procedure_sha256 {doc.sha} is stale, expected {sha}")
        try:
            brief = f16_brief.parse_text(path.read_text(encoding="utf-8"))
        except (OSError, f16_brief.BriefError) as error:
            self.report.problem(f"{stem}.md: {error}")
            brief = None
        if brief is not None:
            weight2 = [g["id"] for g in brief["gates"] if g.get("weight", 2) == 2]
            for gid in weight2:
                if gid not in doc.gates:
                    self.report.problem(f"{name}: weight-2 gate {gid} is not classified in gates")
            for gid in doc.gates:
                if gid not in weight2:
                    self.report.problem(f"{name}: gates id {gid} is not a weight-2 gate of {stem}")
        for entry in doc.entries:
            where = f"{name}: {entry.id}"
            if len(entry.anchor) < MIN_ANCHOR_LENGTH:
                self.report.problem(f"{where}: anchor shorter than {MIN_ANCHOR_LENGTH} characters")
            elif entry.anchor not in text:
                self.report.problem(f"{where}: anchor not found in the procedure text of {stem}.md")
            if entry.type is not None:
                for key in _entry_keys(entry):
                    self.key_ok(where, key)
            if entry.type == "patch-run":
                self.check_patch(where, entry)
            if entry.cls == "prep":
                continue
            if entry.cls in ("step", "marker", "manual") or (entry.cls == "owner" and entry.type is not None):
                self.validate(where, entry_step(entry))
        for gid, item in doc.gates.items():
            if item["class"] in ("gate", "marker"):
                self.validate(f"{name}: gates[{gid!r}]", gate_map_step(stem, gid, item))

    def check_patch(self, where, entry):
        """A patch-run's patch exists in the manifest folder's patches/ and hashes to patch_sha256."""
        path = self.manifest_dir / "patches" / entry.spec["patch"][len(PATCH_DIR):]
        if not path.is_file():
            self.report.problem(f"{where}: patch {path} does not exist")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry.spec["patch_sha256"]:
            self.report.problem(f"{where}: patch {path} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()} differs from patch_sha256")

    def check_rows(self, data):
        """rows.json (when present): its keys and its `automatic` lists; then the partitions (rows.json or 46a's defaults) with the f16-run steps."""
        rows = data.rows
        keys_ok = True
        if rows is not None:
            for invocations in rows["invocations"].values():
                for inv in invocations:
                    for key in inv.only:
                        before = len(self.report.problems)
                        self.key_ok(f"rows.json: {inv.step_id}", key)
                        keys_ok = keys_ok and len(self.report.problems) == before
            for row, keys in rows["exclusions"].items():
                for key in keys:
                    before = len(self.report.problems)
                    self.key_ok(f"rows.json: exclusions[{row}]", key)
                    keys_ok = keys_ok and len(self.report.problems) == before
            expected = automatic_keys(self.registry)
            for row in ROWS_KEYS:
                listed = rows["automatic"].get(row)
                if not rows["invocations"].get(row) and listed is None:
                    continue
                listed = listed or {}
                for key in expected[row]:
                    if key not in listed:
                        self.report.problem(f"rows.json: automatic[{row}]: missing {key!r} (a key the selectors drop by rule)")
                for key in listed:
                    if key not in expected[row]:
                        self.report.problem(f"rows.json: automatic[{row}]: {key!r} is not dropped by any selector rule of row {row}")
        if keys_ok:
            self.check_partitions(rows or {"invocations": {}, "exclusions": {}})

    def check_partitions(self, rows):
        try:
            resolved = resolve_partitions(self.registry, {r: i for r, i in rows["invocations"].items() if i}, rows["exclusions"])
            check_partition(copy.deepcopy(self.registry), [inv for row in ROWS_KEYS for inv in resolved[row]] + self.invocations)
        except UsageError as error:
            self.report.problem(f"partition: {error}")


def check_manifest(repo, manifest_dir=None, briefs_dir=None, only=None, registry=None):
    """B1 / B3: validate the manifest folder against the merged briefs and the registry; returns (problems, lines), both lists of strings.
    Full mode (`only` None) checks every rule; per-brief mode (`only` = brief ids) checks those brief files and the support files alone.
    Reads only the manifest folder, the briefs folder, the registry and (full mode) the `file` triggers; writes nothing."""
    repo = pathlib.Path(repo)
    manifest_dir = pathlib.Path(manifest_dir) if manifest_dir is not None else repo / "tools" / "f16_battery"
    briefs_dir = pathlib.Path(briefs_dir) if briefs_dir is not None else repo / ".scratch" / "f16" / "briefs"
    if not briefs_dir.is_dir():
        raise UsageError(f"briefs folder {briefs_dir} is absent")
    if registry is None:
        try:
            registry = f16_check.load_registry(repo / "tools" / "f16_keys")
        except f16_check.RegistryError as error:
            raise UsageError(f"key registry: {error}") from error
    report = _Report()
    merged = merged_briefs(briefs_dir)
    ids = list(only) if only else None
    if ids is None and not manifest_dir.is_dir():
        report.problem(f"manifest directory {manifest_dir} is absent")
        for stem in merged:
            report.info(_hash_line(stem, procedure_text(briefs_dir / f"{stem}.md")))
        return report.finish("")
    data = read_manifest_folder(manifest_dir, only=set(ids) if ids is not None else None)
    for text in data.problems:
        report.problem(text)
    check = _ManifestCheck(repo, briefs_dir, registry, report, manifest_dir)
    if ids is None:
        for name in data.files:
            found = BRIEF_FILE.match(name)
            if found and name not in SUPPORT_SCHEMAS and found.group(1) not in merged:
                stem = found.group(1)
                report.problem(f"{name}: " + ("ticket 46 briefs are the battery itself and get no manifest file" if stem.startswith("46") else f"{stem} is not a merged brief"))
    for stem in merged if ids is None else ids:
        if stem not in merged:
            report.problem(f"{stem}: not a merged brief")
        elif not (manifest_dir / f"{stem}.json").is_file():
            report.problem(f"{stem}.json: no manifest file for merged brief {stem}")
            report.info(_hash_line(stem, procedure_text(briefs_dir / f"{stem}.md")))
        elif stem in data.briefs:
            check.check_brief(stem, data.briefs[stem])
    check.check_rows(data)
    if ids is None:
        used = {e.marker for doc in data.briefs.values() for e in doc.entries if e.cls == "marker"}
        used |= {g["marker"] for doc in data.briefs.values() for g in doc.gates.values() if g["class"] == "marker"}
        used |= {e.spec["base"] for doc in data.briefs.values() for e in doc.entries if e.type == "patch-run" and e.spec["base"] != "root"}
        for marker in (data.markers or {}):
            if marker not in used:
                report.problem(f"markers.json: marker {marker} is used by no step or gates-map entry")
        if data.pending is not None:
            fired = _fired(repo, data.pending, briefs_dir)
            resolved = {pid: stem for stem, doc in data.briefs.items() for pid in doc.resolves}
            for pid, source in fired.items():
                if pid not in resolved:
                    report.problem(f"pending.json: pending {pid} triggered ({source}) and not resolved")
            for stem, doc in sorted(data.briefs.items()):
                for pid in doc.resolves:
                    if pid in {p["id"] for p in data.pending} and pid not in fired:
                        report.problem(f"{stem}.json: resolves {pid}, which did not fire")
    else:
        for name in ("markers.json", "owner.json", "pending.json"):
            if data.unchecked[name] >= 1:
                report.info(f"unchecked: {data.unchecked[name]} references ({name} absent)")
    docs = list(data.briefs.values())
    if ids is None:
        classes = {}
        for doc in docs:
            for e in doc.entries:
                classes[e.cls] = classes.get(e.cls, 0) + 1
        owners = data.owner or {}
        success = (f"manifest: {len(merged)} merged briefs, {sum(len(d.gates) for d in docs)} weight-2 gates classified, {sum(d.step_count for d in docs)} steps "
                   f"({' '.join(f'{c}={n}' for c, n in sorted(classes.items()))}), {len(data.markers or {})} markers, {len(data.pending or [])} pending, "
                   f"{len(owners)} owner items ({sum(1 for o in owners.values() if o['answer'] is None)} open); 0 problems")
    else:
        success = (f"manifest (briefs {','.join(ids)}): {sum(d.step_count for d in docs)} steps, {sum(len(d.gates) for d in docs)} weight-2 gates classified; "
                   "0 problems")
    return report.finish(success)


# --- comparators (A8) -----------------------------------------------------------------------------------------------------------------
def files_identical(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    return a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes()


def compare_files(pairs):
    found = Findings()
    pairs = list(pairs)
    same = 0
    for a, b in pairs:
        if not pathlib.Path(a).is_file() or not pathlib.Path(b).is_file():
            found.add(a, f"missing file on one side ({a} / {b})")
        elif not files_identical(a, b):
            found.add(a, f"differs from {b}")
        else:
            same += 1
    found.notes.append(f"{same} / {len(pairs)} byte-identical")
    return found


def compare_tree(left, right, pattern):
    found = Findings()
    left, right = pathlib.Path(left), pathlib.Path(right)
    names = {p.relative_to(left) for p in left.rglob(pattern) if p.is_file()} | {p.relative_to(right) for p in right.rglob(pattern) if p.is_file()}
    for rel in sorted(names):
        a, b = left / rel, right / rel
        if not a.is_file() or not b.is_file():
            found.add(rel, f"missing on one side ({a} / {b})")
        elif not files_identical(a, b):
            found.add(rel, f"differs between {left} and {right}")
    found.notes.append(f"{len(names)} file(s) matching {pattern} compared")
    return found


def registration(ctest_json, compile_commands, repo):
    found = Findings()
    repo = pathlib.Path(repo)
    tests = ctest_json.get("tests", [])
    args = {str(a) for t in tests for a in t.get("command", [])}
    for path in sorted(repo.glob("tools/test_f16_*.py")):
        rel = f"tools/{path.name}"
        if rel in REGISTRATION_EXCLUDED:
            found.notes.append(f"excluded from registration: {rel} ({REGISTRATION_EXCLUDED[rel]})")
        elif not any(a == rel or a.endswith("/" + rel) for a in args):
            found.add(rel, "not an argument of any ctest command")
    for stem in REGISTRATION_NAMED:
        rel = f"tools/{stem}.py"
        state = "absent from this tree" if not (repo / rel).is_file() else ("registered" if any(a.endswith("/" + rel) or a == rel for a in args) else "NOT registered")
        found.notes.append(f"named by the ticket: {stem}: {state}")
    if not any(t.get("name") == "phosphor_tests" for t in tests):
        found.add("phosphor_tests", "no ctest test named phosphor_tests")
    for cpp in REGISTRATION_CPP:
        if not any(str(e.get("file", "")).endswith(cpp) for e in compile_commands):
            found.add(cpp, "no compile_commands.json entry")
    return found


def f15_states(baseline, candidate, baseline_dir=None, candidate_dir=None, accepted=None, expected_red=EXPECTED_RED_F15, added=None):
    found = Findings()
    accepted = accepted or {}
    added = F16_ADDED_F15_KEYS if added is None else added
    base = {s["scenario"]: s for s in baseline.get("scenarios", [])}
    cand = {s["scenario"]: s for s in candidate.get("scenarios", [])}
    for name in sorted(set(base) | set(cand)):
        if name in cand and name not in base and name in added:
            state = tuple(cand[name].get(k) for k in F15_TUPLE)
            if state == (True, True, True, None):
                found.notes.append(f"added by F16 ticket {added[name]}: {name} green with a discriminating control")
            else:
                found.add(name, f"added by F16 ticket {added[name]} but not green in the candidate: {list(state)} {F15_TUPLE}")
        elif name not in base or name not in cand:
            found.add(name, f"present in the {'baseline' if name in base else 'candidate'} only")
        elif tuple(base[name].get(k) for k in F15_TUPLE) != tuple(cand[name].get(k) for k in F15_TUPLE):
            found.add(name, f"state differs: {[base[name].get(k) for k in F15_TUPLE]} -> {[cand[name].get(k) for k in F15_TUPLE]} {F15_TUPLE}")
    if baseline_dir is not None and candidate_dir is not None:
        for name in sorted(set(base) & set(cand)):
            a, b = pathlib.Path(baseline_dir) / name, pathlib.Path(candidate_dir) / name
            if a.is_dir() and b.is_dir() and not files_identical(a / "engine.pfm", b / "engine.pfm"):
                if name in accepted:
                    found.notes.append(f"accepted change of engine.pfm: {name} (ticket {accepted[name]})")
                else:
                    found.add(name, "engine.pfm differs from the baseline")
    if expected_red is not None:
        if candidate.get("status") != "RED":
            found.add("status", f"the candidate's top-level status is {candidate.get('status')!r}, expected RED")
        red = {n for n, s in cand.items() if s.get("expectation_met") is False}
        for name in sorted(red - set(expected_red)):
            found.add(name, "expectation_met is false but the scenario is not a declared RED")
        for name in sorted(set(expected_red) - red):
            found.add(name, "declared RED (docs/F15_HANDOFF.md:302) but its expectation_met is not false")
    return found


def f13_states(baseline, candidate):
    found = Findings()
    base = {r["name"]: r for r in baseline.get("results", [])}
    cand = {r["name"]: r for r in candidate.get("results", [])}
    for name in sorted(set(base) | set(cand)):
        if name not in base or name not in cand:
            found.add(name, f"present in the {'baseline' if name in base else 'candidate'} only")
            continue
        a, b = base[name], cand[name]
        diffs = [k for k in F13_FIELDS if a.get(k) != b.get(k)]
        if len(a.get("errors", [])) != len(b.get("errors", [])):
            diffs.append("len(errors)")
        if diffs:
            found.add(name, f"differs in {diffs}")
    for key in ("state", "functional_passed", "corpus_complete"):
        if baseline.get(key) != candidate.get(key):
            found.add("summary", f"top-level {key}: {baseline.get(key)!r} -> {candidate.get(key)!r}")
    return found


RUN_LINE = re.compile(r"^\S+ (?P<s>\S+) (?P<fam>native|apple9) \(sv=\d\) exit (?P<code>-?\d+) fallbackDraws (?P<fd>\S+) validation (?P<v>\d+)")
PX_LINE = re.compile(r"^  (?P<s>\S+) native vs apple9 \(pipeline-sync \d\):(?P<n>\d+) px differ")


def _json(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None


def apple9_f15(out, baseline):
    found = Findings()
    out, baseline = pathlib.Path(out), pathlib.Path(baseline)
    for s in APPLE9_SCENARIOS:
        if not files_identical(out / f"{s}-apple9.png", baseline / f"{s}-apple9.png"):
            found.add(s, f"{s}-apple9.png is not byte-identical to the baseline's")
        for fam in ("native", "apple9"):
            report = _json(out / f"{s}-{fam}.json")
            if report is None:
                found.add(s, f"{s}-{fam}.json is missing or unreadable")
                continue
            draws = ((report.get("pipelines") or {}).get("measured") or {}).get("fallbackDraws")
            if draws != 0:
                found.add(s, f"{s}-{fam}.json: pipelines.measured.fallbackDraws is {draws!r}, expected 0")
            if fam == "apple9" and (report.get("hardware") or {}).get("effective_capabilities") != "apple9":
                found.add(s, f"{s}-apple9.json: hardware.effective_capabilities is not apple9")
    steps = out / "steps.txt"
    runs, pixels = {}, {}
    for line in (steps.read_text(errors="replace").splitlines() if steps.is_file() else []):
        run, px = RUN_LINE.match(line), PX_LINE.match(line)
        if run:
            runs[(run["s"], run["fam"])] = run
            if run["code"] != "0" or run["v"] != "0":
                found.add(run["s"], f"steps.txt {run['fam']} run: exit {run['code']}, validation {run['v']}")
        elif px:
            pixels[px["s"]] = int(px["n"])
            if px["n"] != "0":
                found.add(px["s"], f"steps.txt: native vs apple9 differs in {px['n']} px")
    for s in APPLE9_SCENARIOS:
        if (s, "native") not in runs or (s, "apple9") not in runs or s not in pixels:
            found.add(s, "steps.txt lacks a run line or the native vs apple9 line")
    return found


def _base_key(name):
    return name.split("/rig=")[0]


def completeness(registry, documents, exclusions=None, required_controls=None, gate_ids=None, derived=DEFAULT_DERIVED_RIG_KEYS):
    """A8 (e) over the entries of every row-18 document of one attempt (documents: {"variant": ..., "entries": [...]})."""
    found = Findings()
    exclusions = exclusions or {}
    required = REQUIRED_CONTROLS if required_controls is None else required_controls
    gate_ids = tuple(gate_ids) if gate_ids is not None else (*f16_check.GATE_IDS, f16_check.TEMPORAL)
    entries = [(doc.get("variant"), e) for doc in documents for e in doc.get("entries", [])]
    by_key = {}
    for variant, e in entries:
        by_key.setdefault(e["key"], []).append((variant, e))
    found.data.update(pending=[], listed=[], excluded=[])
    for name in [*(n for n in registry.keys if n not in registry.retired), *derived]:  # (1) an entry per key, with the credit rules
        if name in exclusions:
            found.notes.append(f"excluded for row 18: {name} ({exclusions[name]})")
            found.data["excluded"].append(name)
            continue
        spec = registry.keys.get(name)
        if spec is not None and rigless_script(spec, name):
            covered = any(k.startswith(name + "/rig=") for k in by_key)
        elif spec is not None and variant_only(spec, name):
            covered = any(variant == "overflow" for variant, _ in by_key.get(name, []))
        else:
            covered = name in by_key
        if not covered:
            found.add(name, "no row-18 entry" + (" in a --variant overflow document" if spec is not None and variant_only(spec, name) else ""))
    for variant, e in entries:  # (2) pending keys and (3) expectations
        if e.get("state") == "pending":
            label = f"{e['key']} (owner {e.get('owner')})"
            if e.get("gated"):
                found.add(e["key"], f"gated key is pending (owner {e.get('owner')})")
                found.data["pending"].append(label)
            else:
                found.data["listed"].append(label)
        if not (e.get("expectation") or {}).get("met", False):
            found.add(e["key"], "expectation not met")
    for gate_id in gate_ids:  # (4) a passing gated entry with failing controls per id
        gated = [e for _, e in entries if e.get("gate") == gate_id and e.get("gated")]
        passing = [e for e in gated if e.get("state") == "active" and (e.get("result") or {}).get("pass")]
        if not passing:
            # An id whose every live gated key is excluded for row 18 ("one judging entry per key": its own step judges it, e.g.
            # PAR-5 -> 46c.PAR5-35a-p5k1) has no row-18 entry by construction; that step's own verdict counts in its row (attempt 7b
            # 18.C named PAR-5 although 18.46c.PAR5-35a-p5k1 passed).
            own = sorted(n for n, s in registry.keys.items() if n not in registry.retired and s.get("gate") == gate_id and s.get("gated"))
            if not gated and own and all(n in exclusions for n in own):
                found.notes.append(f"{gate_id}: every gated key is excluded for row 18 and judged by its own step ({' '.join(own)})")
                continue
            found.add(gate_id, "no passing gated active entry")
            continue
        for e in gated:
            for control, result in (e.get("controls") or {}).items():
                if not result.get("fails_gate"):
                    found.add(gate_id, f"key {e['key']}: control {control} does not fail the gate")
        if not any(e.get("controls") for e in passing):
            found.add(gate_id, "no passing gated entry carries a control")
    for gate_id, config in required.items():  # (5) the ticket's required controls
        passing = [e for _, e in entries if e.get("gate") == gate_id and e.get("gated") and e.get("state") == "active" and (e.get("result") or {}).get("pass")]
        for control in config["controls"]:
            for key in (config.get("keys") or (None,)):
                scope = [e for e in passing if key is None or _base_key(e["key"]) == key]
                if not any((e.get("controls") or {}).get(control, {}).get("fails_gate") for e in scope):
                    found.add(gate_id, f"required control {control} is missing or does not fail the gate" + (f" for key {key}" if key else ""))
    return found


def _read_allocations(path):
    report = _json(path)
    value = report.get("gpu_allocations") if isinstance(report, dict) else None
    return value if isinstance(value, int) else None


def _o7_lookup(o7, folder):
    name = folder
    while True:
        if name in o7:
            return o7[name]
        stripped = next((name[: -len(s)] for s in O7_SUFFIXES if name.endswith(s)), None)
        if stripped is None:
            return None
        name = stripped


def o7_report_name(path, base):
    """The name of a report in rows.json `o7_listed`: its path relative to {OUT} (rows/NN/<step>/r*/..., f16-check/a*/...) or to {ROOT}
    (build/f16-gate.../...), run and attempt numbers folded (o7_path_key)."""
    path = pathlib.Path(path)
    for top in (base.get("root"), base.get("out")):   # {ROOT} is {OUT}/root
        if top is not None and pathlib.Path(top) in path.parents:
            return o7_path_key("/" + str(path.relative_to(top)))[1:]
    return str(path)


def o7_program_name(program, base):
    """The name of a recorded program in rows.json `o7_binaries`: relative to {ROOT}, else to {OUT} (`markers/<m>/root/build/...`), else to
    the phase worktree {PHASE} (attempt 7b: `build/f16-base/phosphor` of 8.24.d2 and the patch-run trees `build/f16-patch-cache/...` live
    there, and a step's relative `--binary` is taken from the battery's cwd, the phase worktree); a relative program (a gate's run, cwd
    {ROOT}) as written."""
    path = pathlib.PurePath(program)
    for top in (base.get("root"), base.get("out"), base.get("phase")):
        if path.is_absolute() and top is not None and pathlib.PurePath(top) in path.parents:
            return str(path.relative_to(top))
    return str(path)


def allocations(reports, base, o7, o7_paths=None, listed=None):
    """A8 (f): each report listed with its gpu_allocations and classed; FAIL on FAIL_CLASSES.  WP EXCL (owner method 1, 2026-12-06: rule O7
    holds for every run of the F16 binary, the F15 keys it re-runs included, and no class passes unjudged): a report with gpu_allocations 0
    is PASS; any other report takes its O7 verdict -- `o7` maps a {CHECK} folder to its capture re-run's allocations (O7-ZERO / O7-NONZERO),
    `o7_paths` a report path (absolute, or relative to {CHECK}) to its twin's (class, detail) from o7_twin_verdict (O7-ZERO / O7-WINDOW /
    O7-RESIZE / O7-ACTIVATION pass, O7-LATE / O7-NOTRACE / O7-MISSING fail; a declared control's twin through o7_expected:
    O7-EXPECTED-LATE passes, O7-CONTROL-BROKEN fails; the detail lists the first-use window and activation allocations with their
    labels) or a bare allocation count / None; a report with neither is O7-MISSING unless `listed` (rows.json `o7_listed`: name pattern ->
    why, o7_report_name) names it: O7-LISTED with the reason.  A row 8 / 9 / 11 report above its F15 baseline twin is TWIN-HIGHER.  A file
    without the gpu_allocations field is NO-FIELD: not an engine report (an evaluator's or a reference's JSON)."""
    import fnmatch
    o7_paths = o7_paths or {}
    found = Findings()
    rows_dir = pathlib.Path(base["out"]) / "rows"
    check = pathlib.Path(base["check"]) if base.get("check") else None
    baseline = pathlib.Path(base["baseline"])
    entries, counts = [], {}
    for path in sorted(pathlib.Path(p) for p in reports):
        alloc = _read_allocations(path)
        klass, detail = "NO-FIELD", ""
        if alloc == 0:
            klass = "PASS"
        elif alloc is not None:
            twin = None
            rel_rows = path.relative_to(rows_dir).parts if rows_dir in path.parents else None
            if rel_rows and len(rel_rows) >= 4:
                row, rest_parts = int(rel_rows[0]), pathlib.Path(*rel_rows[3:])
                twin = {8: baseline / rest_parts, 9: baseline / rest_parts, 11: baseline / "apple9-f15" / rest_parts}.get(row)
            rerun = o7_paths.get(str(path))
            if rerun is None and check is not None and check in path.parents:
                parts = path.relative_to(check).parts  # a --family apple9 folder is <check>/family-apple9/<key folder> (f16_check.key_dir)
                folder = parts[1] if parts[0] == f16_check.FAMILY_FOLDER and len(parts) > 2 else parts[0]
                relative = str(path.relative_to(check))
                rerun = o7_paths[relative] if relative in o7_paths else _o7_lookup(o7, folder)
            if isinstance(rerun, tuple):
                klass, detail = rerun
            elif rerun is not None:
                klass = "O7-ZERO" if rerun == 0 else "O7-NONZERO"
            else:
                name = o7_report_name(path, base)
                reason = next((why for pattern, why in sorted((listed or {}).items()) if fnmatch.fnmatchcase(name, pattern)), None)
                klass, detail = ("O7-LISTED", f"rows.json o7_listed: {reason}") if reason else (
                    "O7-MISSING", "no O7 twin (no recorded command, no script-key folder, no capture re-run)")
            if twin is not None and twin.is_file() and (_read_allocations(twin) or 0) < alloc and klass not in FAIL_CLASSES:
                klass, detail = "TWIN-HIGHER", f"F15 baseline twin {twin}: gpu_allocations {_read_allocations(twin)}" + (f"; {detail}" if detail else "")
        entries.append({"path": str(path), "allocations": alloc, "class": klass, **({"detail": detail} if detail else {})})
        counts[klass] = counts.get(klass, 0) + 1
        if klass in FAIL_CLASSES:
            found.add(path, f"{klass}: gpu_allocations {alloc}" + (f"; {detail}" if detail else ""))
    found.data.update(entries=entries, counts=counts)
    found.notes.append("class counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    found.notes.append("base ranges: " + "; ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in BASE_ALLOCATION_RANGES.items()))
    return found


# Battery attempt 4 (2026-12-04): the one-shot outputs of a capture command.  23.2 kept them, and every scene capturing in the measured
# frames (frame 127 of --frames 128 after --warmup 64: 41 of 102) reported 1-3 GPU allocations, 60 of 61 scenes capturing at frame 7
# (inside the warm-up) 0.  Traced on the device (PHOSPHOR_TRACE_GPU_ALLOCATIONS=1, lit-grid-opaque): the measured allocation is the
# lazily created 'Linear HDR RGBA32Float readback' at the capture frame, and the run without these options reports 0.  F15's O7 runs
# have no capture (tools/f15_chess_check.py:138): the re-run measures the frame loop without them, as there.
O7_OUTPUT_OPTIONS = ("--capture-linear", "--capture-linear-frame", "--capture-linear-signal", "--capture-linear-accumulate",
                     "--export-reference", "--export-reference-frame", "--volume-oracle", "--export-fog",
                     "--capture-linear-level")   # 7c 23.2: refused without --capture-linear-signal (tools/f16_o7_shim.py TWIN_DROP)
# Battery attempt 5 (2026-12-05): --volume-oracle is an input, not an output, for a homogeneous-fog scene: the app refuses
# '--fog-homogeneous' without it ('Homogeneous fog requires --fog on and --volume-oracle', src/core/launch_options.cpp:1356), so
# 23.2's fog-pane@fog / -bg / -black re-runs exited 1 with no report.  Those commands keep it (its folder is the re-run's own).
O7_REQUIRED_BY = f16_o7_shim.REQUIRED_BY   # {output: the flags that require it}; the height fixture too (launch_options.cpp:1381)


def without_options(command, options):
    """`command` without each option of `options` and its value tokens (up to the next `--` token)."""
    out, skipping = [], False
    for token in command:
        if token.startswith("--"):
            skipping = token in options
        if not skipping:
            out.append(token)
    return out


REPORT_PATTERNS = ("report.json", "renderer.json", "*-native.json", "*-apple9.json")   # the reports 23.1 classes (b_allocations)
# Attempt 7b, coordinator decision (method 1, no hole): 23.1 also classes every other engine report, whatever its file name (1219 reports with
# allocations > 0 were outside REPORT_PATTERNS: 18.39.d A-hdr.json, pyr-checker / decal captures, the STEPS flagged.json ...).  An engine
# report is a JSON object whose first key is "schema_version" and which has a top-level "gpu_allocations" (src/app report writer: both in
# the first lines); only ENGINE_REPORT_HEAD bytes are read to decide, so a large tool output is never parsed.  O7 twins and status files
# are tool outputs.
ENGINE_REPORT_HEAD = 4096
ENGINE_REPORT_SKIP = (".o7.json", ".status.json")
_ENGINE_REPORT_FIRST = re.compile(rb'\A\s*\{\s*"schema_version"\s*:\s*\d+\s*,')
_ENGINE_REPORT_ALLOCATIONS = re.compile(rb'(?:\{|,)\s*"gpu_allocations"\s*:\s*-?\d+\s*[,}]')


def is_engine_report(path):
    """True when `path` is an engine report by content (see ENGINE_REPORT_HEAD)."""
    path = pathlib.Path(path)
    if not path.name.endswith(".json") or path.name.endswith(ENGINE_REPORT_SKIP):
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(ENGINE_REPORT_HEAD)
    except OSError:
        return False
    return bool(_ENGINE_REPORT_FIRST.match(head) and _ENGINE_REPORT_ALLOCATIONS.search(head))


def find_reports(folder):
    """The reports 23.1 classes under `folder`: REPORT_PATTERNS names and every engine report by content (is_engine_report)."""
    folder = pathlib.Path(folder)
    found = set()
    if folder.is_dir():
        for path in folder.rglob("*.json"):
            if path.name.endswith(ENGINE_REPORT_SKIP) or not path.is_file():
                continue
            if any(fnmatch.fnmatchcase(path.name, pattern) for pattern in REPORT_PATTERNS) or is_engine_report(path):
                found.add(path)
    return found


# Rule O7 for the script keys' twins (WP EXCL, closure round; the owner ruling of 2026-12-06 that WP O7DEC applies, tools/f16_o7_sweep.py
# --window 2): a `--warmup 0` run allocates only in the engine's first-use window, frames 0..O7_WINDOW-1 (the first prepareFrame of every
# subsystem, the BLAS compaction of frame 1), whose allocations are listed with their labels; every later frame allocates nothing.  A rig
# that changes the structure on purpose (ticket 22's activation rigs: a material toggle makes the scene blend at run time) is judged with
# ticket 22's activation listing instead (tools/f16_activation_allocations.py runtime): the late allocations must all lie in the FIRST
# activation, frames [T1, A] -- T1 the first toggle, A the frame its held edit APPLIES (o7_first_activation_end; review 2 of WP EXCL:
# the run's TOTAL held-frames also count a later held edit) -- and add up to the allocations the
# TRANSPARENCY-ACTIVATION lines list there.  A twin whose held edit never applied (the engine's ACTIVATION RIG TIMEOUT line, a first
# activation still held at the last frame) is O7-CUT: its schedule did not hold and no window can be shown.
O7_WINDOW = 2
O7_TRACE = re.compile(r"GPU allocation (\d+)(?: \(frame (\d+)\))?: (.*)$")   # tools/f16_o7_sweep.py TRACE; no frame index: an older binary
O7_LABEL = re.compile(r"'([^']*)'")
# Decision O7-RESIZE (orchestrator, 2026-12-07): src/app/engine.cpp logs the frame of each drawable or render-backing size change after the
# first graph; a resize owns the allocations of exactly those frames.
O7_RESIZE = re.compile(r"Render graph resize \(frame (\d+)\): ")
# Review 2 (2026-12-07): a resize frame owns only REALLOCATIONS -- a label the run allocated on an earlier frame (its size may change) --
# and the graph's heaps; a label first allocated on a resize frame (a lazy allocation at graph build, the depth-copy readback's class)
# stays O7-LATE.
O7_RESIZE_HEAPS = ("Transient heap", "placement heap")
# Attempt 7b (2026-12-17): under `--temporal-views V` the engine renders one view per frame (src/app/engine.cpp:1812, currentView_ =
# presentedFrames_ % V), and a view's own resources (its Hi-Z pyramid, its F13 view signal history) are rebuilt when that view is next
# drawn: 9.1's lifecycle-views2 / -views4 twins (`--resize-every 90`) reallocate them on frames F+1 .. F+V-1 after each resize frame F.
# A resize therefore owns the reallocations of frames F .. F+V-1 (V the report's rendering.views; cut before the next resize), the same
# reallocation rule as the resize frame itself.
# Attempt 7b: a declared scene burst (bench 8 `--scene-burst N --scene-burst-at U`, src/testbench/million_instances.cpp:382 logs
# `MillionInstances: burst of N leaf instances on update U (--scene-burst, ...)`) grows the scene past its capacity on purpose: frame U
# owns the reallocations of the scene buffers it outgrows (a label allocated earlier) and the graph heaps, and frame U+1 the
# `--debug-gpu-scene` readback mirrors (src/platform/metal/gpu_scene_check.cpp readback(): `Scene check ...`, grown to the store's capacity
# at the first check after the growth).  A label first allocated on those frames stays O7-LATE.
O7_BURST = re.compile(r"MillionInstances: burst of \d+ leaf instances on update (\d+) \(--scene-burst")
O7_BURST_CHECK_PREFIX = "Scene check "
# Attempt 7b: a scene that creates a subsystem at a scripted frame, no bench toggle: particles-pool-late creates its emitters (and the
# particle pool) at frame 120 (src/testbench/particle_validation.h:201 LateCreationFrame, particle_validation.cpp:647-648); the engine
# lists that frame (TRANSPARENCY-ACTIVATION, src/app/engine_f16_oit.cpp noteF16ActivationAllocations: the lane's run-time requests
# allocated).  Keyed by the report's `bench` (the scenario's name): {bench: creation frame}.  O7-CREATION passes only when every
# allocation after the window lies on that frame, every label is a particle or transparency one (O7_CREATION_PREFIXES) and their number
# equals the engine's listing for that frame.
O7_SCRIPTED_CREATION = {"Particle validation: particles-pool-late": 120}
O7_CREATION_PREFIXES = ("Particle ", "Transparency ")
# Review 3 (2026-12-07): src/app/engine.cpp logs every bench toggle event with its frame; the first activation's window starts at the
# rig's first toggle frame at or after the first-use window (tools/f16_activation_allocations.py first_toggle_frame: under the twin's
# --warmup 0 that is the first toggle of the timeline), never at the first frame that happened to allocate.
O7_TOGGLE = re.compile(r"Bench toggle \(frame (\d+)\)$")
# Review 3: the labels a transparency activation allocates (ticket 22's first activation), each from its source: the per-frame-slot
# meshlet transparent lists (src/platform/metal/mesh_renderer_transparent.cpp, `Meshlet transparent ...`), the transparency passes' own
# resources (`Transparency ...`: transparency_passes.cpp counters, transparency_passes_lit.cpp lit bindings, rt_consumer.cpp the RT
# pair's per-slot IFT), the graph's Transient heap (the activation's graph rebuild) and the sun RT shadow consumer's tables of the
# full-payload kernel that serves blended casters (shadow_passes.cpp, ticket 18a: `Sun shadow per-slot alpha IFT`).  Any other label on
# an activation frame stays O7-LATE.
# 7c 23.2 (orchestrator decision 2, 2026-12-18): the lobe guide an activation's lane needs (R7 solo-ao: `Lobe guide` x3 in their
# `placement heap`s at the AO activation, src/platform/metal/lobe_guide.cpp) -- accepted only inside an activation whose allocations
# equal ticket 22's listed count, as every activation label.
O7_ACTIVATION_PREFIXES = ("Meshlet transparent ", "Transparency ")
O7_ACTIVATION_LABELS = ("Transient heap", "Sun shadow per-slot alpha IFT", "Lobe guide", "placement heap")
# 7c 23.2 (orchestrator decision 3): a --debug-gpu-scene self-check creates its `Scene check ...` readbacks at its first check
# (src/platform/metal/gpu_scene_check.cpp:33); the engine prints `GPU-SCENE frame F` (presentedFrames_, engine.cpp:2678) and the trace
# indexes that check's frame F or F + 1 (R7 solo-ao: GPU-SCENE frame 9, readbacks on frame 10).  Only the FIRST check's frames own them;
# a `Scene check` allocation on any later frame stays O7-LATE.
O7_SCENE_CHECK = re.compile(r"GPU-SCENE frame (\d+) ")
# 7c 23.2 (orchestrator decision 4, O7-EDIT): a declared scripted edit owns REALLOCATIONS only -- a label allocated on an earlier frame,
# or a 0-byte memoryless graph texture of a recompile -- on frames U..U+2 (O7_EDIT_SPAN: the three frame slots each meeting the edit),
# for these triggers only:
#   * O7_SCRIPTED_EDITS, the report's bench -> its update: decal-attached-orphan-reuse creates a quad with a new mesh on the recycled
#     EntityID at update 61 (src/testbench/decal_validation.cpp:811-821, ReuseUpdate): a new bucket grows the slots (scene_store.cpp:1238);
#   * the R7 route rig's unroute frame (`ROUTE-LATE ... unroute-frame N`): the routed instances leave the static probe set and
#     reflection_passes.cpp:147-148 replaces `Full static scene probe slots` (an engine residual left open for F17/OPT, the handoff);
#   * the frame after `Shaders reloaded` (--debug-hot-reload swaps every pipeline, the per-slot alpha IFTs are rebuilt);
#   * under --debug-rt-proxy-transition (an `RT-PROXY-TRANSITION` line): the frame of `RT: material assignment promotes protected meshes
#     to full geometry` (engine.cpp:1748-1763 reloads the RT scene) through its BLAS compaction frame C (the next frame allocating `RT
#     compacted BLAS`) and C+1..C+3, the three frame sets that first use the rebuilt state (their RT readbacks grow slot by slot), and
#     the frames S..S+2 of the rig's material growth (`GPU scene buffers reallocated during the frame loop`); the startup RT build
#     (frame 0, its compaction C, C+1..C+3) is the same sequence: full-upload-drop's frame-2 recompile allocates a 0-byte memoryless depth.
# A trigger line's frame is the frame of the next traced allocation.  A label first allocated on those frames stays O7-LATE.
O7_EDIT_SPAN = 3
O7_SCRIPTED_EDITS = {"Decal validation: decal-attached-orphan-reuse": 61}
O7_UNROUTE = re.compile(r"ROUTE-LATE .*\bunroute-frame (\d+)")
O7_EDIT_NEXT = (("promote", "RT: material assignment promotes protected meshes to full geometry"), ("reload", "Shaders reloaded: generation "),
                ("scene-growth", "GPU scene buffers reallocated during the frame loop"))
O7_PROXY_RIG = "RT-PROXY-TRANSITION "
O7_ZERO_BYTES = re.compile(r" 0 bytes$")


def _o7_activation_label(label):
    return label in O7_ACTIVATION_LABELS or label.startswith(O7_ACTIVATION_PREFIXES)


def _o7_label(text):
    """`Textures 'Linear HDR' 4096 bytes` -> `Linear HDR`; a placement heap (no quoted label) keeps its kind."""
    match = O7_LABEL.search(text)
    return match.group(1) if match else re.sub(r" \d+ bytes$", "", text).strip()


def _o7_counts(items):
    counts = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return ", ".join(f"{label} x{n}" if n > 1 else label for label, n in sorted(counts.items()))


def o7_twin_held_frames(report):
    """The frames the twin's own trace (tools/f16_o7_shim.py twin_trace) flags FrameHeldBlend, sorted; None without that file or rows."""
    import f16_activation_gate as activation
    return activation.held_frame_list(f16_o7_shim.twin_trace(report))


def o7_first_activation_end(t1, gate, toggles, held_frames, frames):
    """(A, None) or (None, why): the frame A at which the first activation's held edit applies (review 2 of WP EXCL, findings 1 and 2) --
    tools/f16_activation_gate.py first_activation_end, the rule the run-time allocation check shares; `gate` is the parsed gate line
    (held, applies) or None."""
    import f16_activation_gate as activation
    return activation.first_activation_end(t1, gate["held"] if gate else 0, gate["applies"] if gate else 0, toggles, held_frames, frames)


def o7_twin_verdict(report, log, window=O7_WINDOW, facts=None):
    """(class, detail) of one script-key twin: its report `<stem>.o7.json` and its output `<stem>.o7.log` (tools/f16_o7_shim.py).
    O7-MISSING  no twin report (the twin did not run or crashed);
    O7-ZERO     gpu_allocations 0;
    O7-NOTRACE  allocations without a frame-indexed trace, or fewer traced allocations than the report counts (the window cannot be shown);
    O7-WINDOW   every allocation in frames 0..window-1 (listed with labels); under --temporal-views V (the report's rendering.views)
                the window is frames 0..max(window, V)-1: the engine draws one view per frame (src/app/engine.cpp:1812), so view k's
                first prepareFrame is frame k (attempt 7b, 9.1's lifecycle-views4);
    O7-RESIZE   allocations after the window only on resize frames (decision O7-RESIZE: the frames of the engine's `Render graph resize
                (frame F)` lines, where the drawable or render-backing size changed, and under --temporal-views V the next V-1 frames,
                where each view rebuilds its own resources: attempt 7b), each a reallocation of a label allocated on an earlier frame or a
                graph heap (review 2: O7_RESIZE_HEAPS), listed with labels;
    O7-BURST    allocations after the window only on a declared scene burst (O7_BURST: frame U, reallocations and graph heaps; frame U+1,
                the reallocated `Scene check ...` mirrors), resize reallocations aside, listed with labels;
    O7-CHECK    7c 23.2 decision 3: allocations after the window only the first --debug-gpu-scene check's `Scene check ...` readbacks
                (O7_SCENE_CHECK), resize / burst reallocations aside, listed;
    O7-EDIT     7c 23.2 decision 4: allocations after the window only reallocations (or 0-byte memoryless textures) on a declared
                scripted edit's frames (O7_EDIT_SPAN: O7_SCRIPTED_EDITS, the R7 unroute frame, the frame after `Shaders reloaded`, the
                --debug-rt-proxy-transition reload / compaction / material growth frames), the earlier exemptions aside, listed;
    O7-CREATION the scene's scripted creation frame (O7_SCRIPTED_CREATION), no bench toggle: every allocation after the window on that
                frame, particle or transparency labels, as many as the engine's TRANSPARENCY-ACTIVATION line for it, listed;
    O7-ACTIVATION  allocations after the window (resize reallocations aside), all inside the first activation and matching ticket 22's
                listed counts (listed): frames [T1, A], T1 the rig's first toggle frame at or after the window (the engine's `Bench toggle
                (frame F)` lines, review 3), A the frame its held edit applies (o7_first_activation_end: the last held frame of the twin's own
                trace from T1 on, plus one; without a trace T1 + held-frames, capped before the next flip when several edits applied --
                review 2 of WP EXCL: the run's TOTAL held-frames also count the later held edits), every label one an activation
                allocates (O7_ACTIVATION_PREFIXES / O7_ACTIVATION_LABELS).  Decision 5 (2026-12-07): an activation's graph rebuild is its
                apply frame (the engine lists it, and a declared scene's toggle frame, src/app/engine_f16_oit.cpp); a transient heap growth
                on any other frame stays LATE -- the blend-gate-off control applies at T1 with held-frames 0 and its passes enter the graph
                after its applied-absent frames (its rows.json o7_controls pin);
    O7-CUT      the twin's schedule did not hold (review 2 of WP EXCL, finding 1): the engine printed `ACTIVATION RIG TIMEOUT` (a held edit
                waited the bound, or the run ended with a flip still due), or the first activation is still held at the last frame of the
                run: it never completed, so no window can be shown;
    O7-LATE     an allocation after the window outside them (listed: `frame F: label xN`).
    `facts` (a dict, filled in place) receives what a declared control's pin needs (o7_expected): t1, held (the first activation's,
    A - T1), held_total (the gate line's), absent (applied-absent-frames), outside (the (frame, label) allocations after the window
    outside the first activation and the resize reallocations), foreign (labels no activation allocates inside it) and counted (the
    window's allocations equal the listing's)."""
    import f16_activation_gate as activation   # the TRANSPARENCY-ACTIVATION / TRANSPARENCY-GATE line formats (ticket 22)

    alloc = _read_allocations(report)
    if alloc is None:
        return "O7-MISSING", f"no twin report {pathlib.Path(report).name}"
    if alloc == 0:
        return "O7-ZERO", ""
    try:
        lines = pathlib.Path(log).read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    trace, activations, gate, resized, toggles, timeouts = [], [], None, set(), [], []
    zero, pending, triggers, checks, proxy = set(), [], [], [], False   # 7c 23.2: O7-EDIT triggers, first GPU-SCENE check
    facts = {} if facts is None else facts
    for line in lines:
        match = O7_TRACE.search(line)
        if match:
            frame, label = int(match.group(2)) if match.group(2) is not None else -1, _o7_label(match.group(3))
            trace.append((frame, label))
            if O7_ZERO_BYTES.search(match.group(3)) and "memoryless" in label:
                zero.add((frame, label))
            triggers += [(kind, frame) for kind in pending]
            pending = []
            continue
        pending += [kind for kind, needle in O7_EDIT_NEXT if needle in line]
        proxy = proxy or O7_PROXY_RIG in line
        match = O7_UNROUTE.search(line) or O7_SCENE_CHECK.search(line)
        if match:
            (triggers.append(("unroute", int(match.group(1)))) if match.re is O7_UNROUTE else checks.append(int(match.group(1))))
            continue
        match = O7_RESIZE.search(line)
        if match:
            resized.add(int(match.group(1)))
            continue
        match = O7_TOGGLE.search(line)
        if match:
            toggles.append(int(match.group(1)))
            continue
        match = activation.ACTIVATION_LINE.fullmatch(line.strip())
        if match:
            activations.append((int(match.group(1)), int(match.group(2))))
            continue
        match = activation.GATE_LINE.fullmatch(line.strip())
        if match:
            gate = dict(zip(("held", "applies", "absent", "uncovered", "allocations"), map(int, match.groups())))
            continue
        if activation.TIMEOUT_LINE.fullmatch(line.strip()):
            timeouts.append(line.strip())
    if timeouts:   # review 2 of WP EXCL, finding 1: a cut schedule is never a pass, whatever the allocations look like
        return "O7-CUT", f"the twin's schedule was cut: {'; '.join(timeouts)}"
    if not trace or any(frame < 0 for frame, _ in trace) or len(trace) < alloc:
        return "O7-NOTRACE", (f"gpu_allocations {alloc}, {len(trace)} traced allocation(s)"
                              + (", no frame index (a binary without the frame trace)" if any(f < 0 for f, _ in trace) else ""))
    doc = _json(report) if isinstance(_json(report), dict) else {}
    views = (doc.get("rendering") or {}).get("views") if isinstance(doc.get("rendering"), dict) else None
    views = views if type(views) is int and views >= 1 else 1
    window = max(window, views)   # attempt 7b: under --temporal-views V, view k is first drawn (its first prepareFrame) on frame k
    first_use = [label for frame, label in trace if frame < window]
    late = [(frame, label) for frame, label in trace if frame >= window]
    head = f"first-use window frames 0-{window - 1}: {len(first_use)} ({_o7_counts(first_use)})" if first_use else "first-use window: none"
    if not late:
        return "O7-WINDOW", head

    def listing(items):
        frames = sorted({frame for frame, _ in items})
        return "; ".join(f"frame {f}: {_o7_counts(label for frame, label in items if frame == f)}" for f in frames)

    first_frame = {}
    for frame, label in trace:
        first_frame[label] = min(frame, first_frame.get(label, frame))
    owned = set()   # attempt 7b: a resize frame and, under --temporal-views V, the next V-1 frames (each view rebuilds its resources)
    for start in sorted(resized):
        nxt = min((f for f in resized if f > start), default=None)
        owned.update(f for f in range(start, start + views) if nxt is None or f < nxt)

    def reallocated(frame, label):
        return label in O7_RESIZE_HEAPS or first_frame[label] < frame

    on_resize, rest = [], []
    for frame, label in late:   # review 2: a resize frame owns a reallocation (an earlier frame's label) or a graph heap
        reallocation = frame in owned and reallocated(frame, label)
        (on_resize if reallocation else rest).append((frame, label))
    if on_resize:
        head += f"; resize frames (decision O7-RESIZE, reallocations{f', {views} temporal views' if views > 1 else ''}): {listing(on_resize)}"
    if not rest:
        return "O7-RESIZE", head
    bursts = {int(m.group(1)) for m in map(O7_BURST.search, lines) if m}
    if bursts:   # attempt 7b: a declared scene burst owns its reallocations (frame U) and the scene check mirrors (frame U + 1)
        on_burst = [(frame, label) for frame, label in rest if reallocated(frame, label) and (
            frame in bursts or (frame - 1 in bursts and label.startswith(O7_BURST_CHECK_PREFIX)))]
        if on_burst:
            head += f"; scene burst at update {sorted(bursts)} (--scene-burst, reallocations): {listing(on_burst)}"
            rest = [item for item in rest if item not in on_burst]
            if not rest:
                return "O7-BURST", head
    if checks:   # 7c 23.2 decision 3: the first --debug-gpu-scene check's readbacks
        first_check = {checks[0], checks[0] + 1}
        on_check = [(frame, label) for frame, label in rest if frame in first_check and label.startswith(O7_BURST_CHECK_PREFIX)]
        if on_check:
            head += f"; first --debug-gpu-scene check (GPU-SCENE frame {checks[0]}, its readbacks): {listing(on_check)}"
            rest = [item for item in rest if item not in on_check]
            if not rest:
                return "O7-CHECK", head
    edits = o7_edit_frames(triggers, proxy, O7_SCRIPTED_EDITS.get(doc.get("bench")), trace)
    if edits:   # 7c 23.2 decision 4: a declared scripted edit owns reallocations and 0-byte memoryless textures on its frames
        on_edit = [(frame, label) for frame, label in rest if frame in edits and (first_frame[label] < frame or (frame, label) in zero)]
        if on_edit:
            why = "; ".join(f"{name} frames {lo}-{hi}" for name, (lo, hi) in sorted({v: None for v in edits.values()}, key=lambda v: v[1]))
            head += f"; scripted edits (O7-EDIT, reallocations only: {why}): {listing(on_edit)}"
            rest = [item for item in rest if item not in on_edit]
            if not rest:
                return "O7-EDIT", head
    new_on_resize = [(frame, label) for frame, label in rest if frame in resized]
    if new_on_resize:
        head += f"; NEW labels on resize frames (no earlier allocation, review 2): {listing(new_on_resize)}"
    listed = [(frame, n) for frame, n in activations if n > 0 and frame >= window]
    creation = O7_SCRIPTED_CREATION.get(doc.get("bench"))
    if listed and creation is not None and not any(frame >= window for frame in toggles):
        foreign = [(frame, label) for frame, label in rest if frame != creation or not label.startswith(O7_CREATION_PREFIXES)]
        counted = sum(n for frame, n in listed if frame == creation)
        if not foreign and counted == len(rest):
            return "O7-CREATION", (f"{head}; scripted creation frame {creation} of {doc.get('bench')} (O7_SCRIPTED_CREATION, the engine lists "
                                   f"{counted}): {listing(rest)}")
        return "O7-LATE", (f"{head}; LATE against the scripted creation frame {creation}: "
                           + (f"outside it or not a particle / transparency label: {listing(foreign)}; " if foreign else "")
                           + f"{len(rest)} allocation(s) after the window, the listing counts {counted} on frame {creation}: {listing(rest)}")
    if listed:
        t1 = min((frame for frame in toggles if frame >= window), default=None)
        if t1 is None:
            return "O7-LATE", (f"{head}; LATE: ticket 22 lists an activation but no `Bench toggle (frame F)` line at or after frame {window} "
                               f"places its window (review 3): {listing(rest)}")
        start = t1
        frames = _json(report).get("frames") if isinstance(_json(report), dict) else None
        end, why = o7_first_activation_end(t1, gate, toggles, o7_twin_held_frames(report), frames if isinstance(frames, int) else None)
        if end is None:
            return "O7-CUT", f"{head}; the first activation (first toggle at frame {t1}) never completed: {why}"
        inside = [(frame, label) for frame, label in rest if start <= frame <= end]
        outside = [(frame, label) for frame, label in rest if not start <= frame <= end]
        foreign = [(frame, label) for frame, label in inside if not _o7_activation_label(label)]
        counted = sum(n for frame, n in listed if start <= frame <= end)
        # 7c 23.2 (orchestrator decision 1): every LATER listed activation -- a TRANSPARENCY-ACTIVATION line on a frame with its own
        # `Bench toggle` after the first activation (OIT5-f order-grow: the spawn frame 300 grows the order ICB inside its listed
        # activation, 46c.json OIT5-f) -- owns that frame's allocations when they are activation labels and exactly the listed count.
        # A listed frame without its own toggle (the blend-gate-off control's frame T1+1 transient heap, decision 5) stays outside.
        later_ok = []
        for frame, n in listed:
            if start <= frame <= end or frame not in toggles:
                continue
            items = [item for item in outside if item[0] == frame]
            if len(items) == n and all(_o7_activation_label(label) for _, label in items):
                later_ok += items
        if later_ok:
            outside = [item for item in outside if item not in later_ok]
            head += f"; later listed activations (own toggle, exact count): {listing(later_ok)}"
        facts.update(t1=t1, held=end - t1, held_total=gate["held"] if gate else 0, absent=gate["absent"] if gate else None, outside=outside,
                     foreign=foreign, counted=len(inside) == counted)
        if not outside and not foreign and len(inside) == counted:
            return "O7-ACTIVATION", (f"{head}; first activation frames [{start}, {end}] (the first toggle at frame {t1}, ticket 22 listing): "
                                     f"{listing(rest)}")
        why = [f"outside it: {listing(outside)}"] if outside else []
        why += [f"labels no activation allocates: {listing(foreign)}"] if foreign else []
        why += [f"{len(inside)} allocation(s) inside it, the listing counts {counted}"] if len(inside) != counted else []
        return "O7-LATE", (f"{head}; LATE against the first activation [{start}, {end}] (the first toggle at frame {t1}): "
                           + "; ".join(why) + f"; all after the window: {listing(rest)}")
    facts.update(late=list(rest), first=dict(first_frame))   # 7c 23.2 decision 5: a declared expected-late report's pin (o7_expected_report)
    return "O7-LATE", f"{head}; LATE: {listing(rest)}"


def o7_edit_frames(triggers, proxy, scripted, trace):
    """7c 23.2 decision 4: {frame: (trigger name, (first, last))} of the declared scripted edits (O7_EDIT_SPAN, module comment)."""
    windows = []
    if proxy:   # the startup RT build is the same sequence as a promote reload: build frame 0, compaction C, C+1..C+3 (0-byte recompiles)
        compaction = min((f for f, label in trace if f > 0 and label == "RT compacted BLAS"), default=0)
        windows.append((f"proxy-transition startup RT build, compaction {compaction}", 0, compaction + O7_EDIT_SPAN))
    if scripted is not None:
        windows.append((f"scripted edit update {scripted}", scripted, scripted + O7_EDIT_SPAN - 1))
    for kind, frame in triggers:
        if kind == "unroute":
            windows.append((f"route unroute frame {frame}", frame, frame + O7_EDIT_SPAN - 1))
        elif kind == "reload":
            windows.append((f"shader reload frame {frame}", frame, frame + O7_EDIT_SPAN - 1))
        elif kind == "scene-growth" and proxy:
            windows.append((f"proxy-transition material growth frame {frame}", frame, frame + O7_EDIT_SPAN - 1))
        elif kind == "promote" and proxy:
            compaction = min((f for f, label in trace if f > frame and label == "RT compacted BLAS"), default=frame)
            windows.append((f"proxy-transition RT reload frame {frame}, compaction {compaction}", frame, compaction + O7_EDIT_SPAN))
    frames = {}
    for name, lo, hi in windows:
        for f in range(lo, hi + 1):
            frames.setdefault(f, (name, (lo, hi)))
    return frames


# rows.json o7_controls' o7_expect -> the class the control's twin must take.  Attempt 7b: "none" -- a backend control that starts NO renderer
# process (tools/f16_particle_media_check.py run_control: particles-fog / particles-soft re-read the gate run's captures) has no twin;
# its 23.2 job is met only with zero twins, and a twin under it is O7-CONTROL-BROKEN.
O7_EXPECT = {"late": "O7-LATE", "none": None}


def o7_exit_mismatch(code, log):
    """Review 2 of WP EXCL, finding 1: why a command twin's exit status and its log disagree, None when they agree.  The renderer prints
    `EXIT <code>` last; a status the log does not show (a kill, a crash after the report was written, a twin cut short by the runner's
    timeout) is not a complete run, whatever its report says.  A twin that exits non-zero by design (a corruption control: exit 1, a void:
    exit 3) agrees with its own EXIT line."""
    try:
        lines = pathlib.Path(log).read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    logged = next((int(m.group(1)) for m in map(re.compile(r"^EXIT (-?\d+)$").fullmatch, (l.strip() for l in reversed(lines))) if m), None)
    if logged is None:
        return None if code == 0 else f"the twin exited {code} and its log has no EXIT line"
    return None if logged == code else f"the twin exited {code}, its log ends with EXIT {logged}"


def o7_control_name(job, relative):
    """The backend control of a script job's twin: the job's own `--control` (a control job, a recorded control run), else a twin under the
    key folder's `control-<name>/` (`relative`: the twin's path inside the job's output folder); None for the key's own reports."""
    if "--control" in job.argv:
        return job.argv[job.argv.index("--control") + 1]
    parts = pathlib.PurePath(relative).parts
    return parts[0][len("control-"):] if len(parts) > 1 and parts[0].startswith("control-") else None


O7_PIN_FRAME = re.compile(r"T1\+(\d+|applied-absent-frames)")


def o7_pin_mismatch(pin, facts):
    """Review 5 (2026-12-07): why a LATE twin is not exactly its control's pin (None when it is).  The pin {"label", "count", "frame"}
    names the only allocations allowed outside the first activation: `count` x `label` on frame T1 + N, N an integer or the gate line's
    applied-absent-frames (`T1+applied-absent-frames`: the frame the blend-gate-off control's passes enter the graph).  Inside the first
    activation every allocation must still be an activation label and match ticket 22's listed count."""
    if "t1" not in facts:
        return "no first activation placed (no listing or no toggle line)"
    offset = O7_PIN_FRAME.fullmatch(pin["frame"]).group(1)
    if offset == "applied-absent-frames":
        if facts.get("absent") is None:
            return "no TRANSPARENCY-GATE line (applied-absent-frames unknown)"
        offset = facts["absent"]
    frame = facts["t1"] + int(offset)
    want = [(frame, pin["label"])] * pin["count"]
    problems = []
    if sorted(facts["outside"]) != want:
        got = "; ".join(f"frame {f}: {label}" for f, label in sorted(facts["outside"])) or "none"
        problems.append(f"outside the first activation: {got}, the pin {pin['count']} x {pin['label']!r} at frame {frame} "
                        f"({pin['frame']}, T1 {facts['t1']})")
    if facts["foreign"]:
        problems.append("labels no activation allocates inside it: " + "; ".join(f"frame {f}: {label}" for f, label in facts["foreign"]))
    if not facts["counted"]:
        problems.append("the first activation's allocations differ from the listed count")
    return "; ".join(problems) or None


def o7_expected(verdict, key, control, controls, facts=None):
    """Decision 2 (orchestrator, 2026-12-07): a control that rows.json `o7_controls` declares `"o7_expect": "late"` for `key` PASSES only
    when its twin is O7-LATE with exactly the pinned LATE allocations (review 5: o7_pin_mismatch over o7_twin_verdict's `facts`;
    O7-EXPECTED-LATE, its reason and the LATE detail kept) and FAILS otherwise (O7-CONTROL-BROKEN: a control that stops failing, or fails
    for another reason, is a broken control); every other twin keeps its verdict."""
    spec = (controls or {}).get(key, {}).get(control) if control else None
    if spec is None:
        return verdict
    klass, detail = verdict
    if spec["o7_expect"] == "none":   # attempt 7b: the control was declared to start no renderer process, yet a twin exists
        return "O7-CONTROL-BROKEN", (f"rows.json o7_controls {key} control {control} declares no renderer process ({spec['why']}), "
                                     f"the twin is {klass}" + (f": {detail}" if detail else ""))
    expected = O7_EXPECT[spec["o7_expect"]]
    pin = spec["late"]
    if klass == expected:
        mismatch = o7_pin_mismatch(pin, facts or {})
        if mismatch is None:
            return "O7-EXPECTED-LATE", f"rows.json o7_controls {key} control {control}: {spec['why']}; {detail}"
        return "O7-CONTROL-BROKEN", f"rows.json o7_controls {key} control {control}: LATE, not its pin: {mismatch}; {detail}"
    return "O7-CONTROL-BROKEN", (f"rows.json o7_controls {key} control {control} expects {expected}, the twin is {klass}"
                                 + (f": {detail}" if detail else ""))


def o7_expected_report(verdict, covers, specs, base, facts):
    """7c 23.2 decision 5: a command twin whose covered report rows.json `o7_expected_reports` names (o7_report_name with `base`) is a
    declared negative control: O7-EXPECTED-LATE only when the twin is O7-LATE with its LATE allocations exactly on the declared frames,
    each a reallocation (o7_twin_verdict's `facts["late"]`, `facts["first"]`); O7-CONTROL-BROKEN otherwise.  Other twins keep their verdict."""
    import fnmatch

    if not specs or base is None:
        return verdict
    names = [o7_report_name(c, base) for c in covers]
    match = next(((pattern, spec) for name in names for pattern, spec in sorted(specs.items()) if fnmatch.fnmatchcase(name, pattern)), None)
    if match is None:
        return verdict
    pattern, spec = match
    klass, detail = verdict
    if klass != "O7-LATE":
        return "O7-CONTROL-BROKEN", f"rows.json o7_expected_reports {pattern} expects O7-LATE, the twin is {klass}" + (f": {detail}" if detail else "")
    late, first = facts.get("late"), facts.get("first") or {}
    frames = sorted({f for f, _ in late}) if late else None
    if frames != spec["frames"] or any(first.get(label, frame) >= frame for frame, label in late):
        return "O7-CONTROL-BROKEN", (f"rows.json o7_expected_reports {pattern}: LATE, not its pin (frames {spec['frames']}, reallocations "
                                     f"only): {detail}")
    return "O7-EXPECTED-LATE", f"rows.json o7_expected_reports {pattern}: {spec['why']}; {detail}"


def o7_rendererless_control(job, controls):
    """The rows.json o7_controls reason of a script control job declared `"o7_expect": "none"` (it starts no renderer process), else None."""
    if "--control" not in job.argv:
        return None
    spec = (controls or {}).get(job.key, {}).get(job.argv[job.argv.index("--control") + 1])
    return spec["why"] if spec and spec["o7_expect"] == "none" else None


def _o7_twin_expected(twin, job, relative, controls):
    """A script job's twin `twin` (its path inside the job's output folder: `relative`) through o7_twin_verdict and o7_expected."""
    facts = {}
    verdict = o7_twin_verdict(twin, f16_o7_shim.twin_log(twin), facts=facts)
    return o7_expected(verdict, job.key, o7_control_name(job, relative), controls, facts)


# WP EXCL (owner method 1): the twins of the reports outside {CHECK}'s captures.  A report written by a renderer process whose command line
# is recorded gets a twin of that command (f16_o7_shim.twin_argv: --warmup 0, the one-shot outputs dropped, the allocation trace on), one
# per distinct twin command line (o7_twin_identity), its verdict shared by every report it covers.  Recorded commands: the `command` of
# every run_checked status file (`<log>.status.json`: f16_check captures and self-checks, the F15 tools, the clip checks, the gates' runs)
# and every renderer command of plan.txt (the battery's direct steps, `zsh -c` scripts included).  A report inside the key folder of a
# script key in any f16_check output (results.json beside manifest.json: own-folder f16-runs, gate runs) is covered by a backend re-run
# through the O7 shim, one per (key, forward), as {CHECK}'s.
O7_RUN_NUMBER = re.compile(r"(/rows/\d+/[^/]+/)r\d+/|(/f16-check/)a\d+/")
SHELL_OPERATOR = re.compile(r"^(?:[;&|<>()]+|\d+>.*|>.*)$")


def o7_path_key(path):
    """A report path with its battery run and attempt numbers folded (`rows/18/18.08.a4/r2/x` -> `rows/18/18.08.a4/r*/x`, `f16-check/a3/` ->
    `f16-check/a*/`): plan.txt names a step's first run, and a step may have run again."""
    return O7_RUN_NUMBER.sub(lambda m: m.group(1) + "r*/" if m.group(1) else m.group(2) + "a*/", str(path))


def _shell_words(text):
    text = re.sub(r"(?<![\w-])\d+(?=[<>])", "", text)   # `2>&1`: the descriptor of a redirection is not an argument
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return text.split()   # plan.txt joins argv words with spaces, unquoted: an unbalanced quote falls back to the words


def renderer_commands(words, binary_name="phosphor"):
    """The renderer command lines inside one argv: each run of words from a path whose basename is the binary up to a shell operator; the
    script of `zsh -c` / `bash -c` / `sh -c` is split and searched too."""
    found, i = [], 0
    while i < len(words):
        word = words[i]
        if word == "-c" and i > 0 and _base(words[i - 1]) in ("zsh", "bash", "sh") and i + 1 < len(words):
            found += renderer_commands(_shell_words(words[i + 1]), binary_name)
            i += 2
            continue
        if "/" in word and _base(word) == binary_name:
            j = i + 1
            while j < len(words) and not SHELL_OPERATOR.match(words[j]):
                j += 1
            found.append(list(words[i:j]))
            i = j
            continue
        i += 1
    return found


# Attempt 7b: a status file may record the environment its tool added ("env": tools/f15_aniso_lobe_check.py's PHOSPHOR_DIAGNOSTIC_DENOISE_*
# change the run, src/platform/metal/denoise_passes.cpp:65-82); the twin exports it (o7_env_prelude).  The Metal debug layers (MTL_*) are
# left out: they do not change the engine's GpuMemory accounting, and the validated runs are row 22's.
O7_TWIN_ENV_SKIP = ("MTL_", "PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE")   # 7c 23.2: tools/f16_o7_shim.py TWIN_ENV_DROP


def o7_env_prelude(status):
    """`export K=V; ...` of a status file's recorded "env" (O7_TWIN_ENV_SKIP left out), or None."""
    try:
        env = json.loads(pathlib.Path(status).read_text()).get("env")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(env, dict):
        return None
    kept = sorted((k, v) for k, v in env.items() if isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)
                  and not k.startswith(O7_TWIN_ENV_SKIP))
    return "; ".join(f"export {k}={shlex.quote(v)}" for k, v in kept) or None


def _o7_status_commands(roots):
    """(argv, status path) of every run_checked status file under `roots` that records a command."""
    for top in roots:
        for status in sorted(pathlib.Path(top).rglob("*.status.json")):
            try:
                command = json.loads(status.read_text()).get("command")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(command, list) and command and all(isinstance(w, str) for w in command):
                yield command, status


# Attempt 7b: the patch-run judges (tools/f16_battery/patches/run_controls.py Context.run, ctrl_step.py's 29.g5 / 09a.d3 / 09b1.f3 ...) keep
# no status file: each renderer log starts with the line `$ <argv joined by spaces>`.  23.1 had 182 reports of those runs O7-MISSING.
O7_LOGGED_ARGV = "$ "


def _o7_logged_commands(roots):
    """(argv, log path) of every `*.log` under `roots` whose first line records its command (O7_LOGGED_ARGV)."""
    for top in roots:
        for log in sorted(pathlib.Path(top).rglob("*.log")):
            try:
                with log.open("r", errors="replace") as handle:
                    first = handle.readline(1 << 16)
            except OSError:
                continue
            if first.startswith(O7_LOGGED_ARGV):
                yield _shell_words(first[len(O7_LOGGED_ARGV):].strip()), log


def _o7_resolve(path, status, cwds):
    """(absolute path, the folder a relative path was taken from or None) of a path named by a recorded command: a relative one (a gate's
    run, whose cwd is the battery root) is taken from the first of `cwds` or of the status file's folders in which it exists."""
    if pathlib.PurePath(path).is_absolute():
        return pathlib.Path(path), None
    for base in [*(pathlib.Path(c) for c in cwds), *(pathlib.Path(status).parents if status is not None else ())]:
        if (base / path).exists():
            return base / path, base
    return None, None


# Attempt 7b: 18.46c.STEPS-23b-136-* run `zsh -c 'S=$(git worktree list --porcelain | sed -n ...)/assets/sponza/Sponza.gltf; setopt
# pipefail; {BIN} --scene "$S" ...'`; their twins ran `--scene $S` literally (Failed to load glTF: $S, 4 O7-MISSING).  plan.txt prints the
# `-c` script verbatim as its line's last word, so a renderer command of a plan line that names a shell variable takes the script's prelude
# (the text before the binary) when every statement of it is an assignment or a `setopt`, and its twin runs through `zsh -c`.
O7_PRELUDE_STATEMENT = re.compile(r"\s*(?:[A-Za-z_][A-Za-z0-9_]*=\S.*|setopt\s+[A-Za-z_ ]+)\s*")


def _top_level_statements(text):
    """`text` split on `;` and newlines outside quotes and `$( )` / `( )`; None when its quotes or parentheses do not balance."""
    out, current, depth, quote, i = [], [], 0, None, 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\" and quote == '"' and i + 1 < len(text):
                current.append(text[i:i + 2])
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return None
        elif ch in ";\n" and depth == 0:
            out.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    if quote or depth:
        return None
    out.append("".join(current))
    return [statement for statement in out if statement.strip()]


def o7_script_prelude(line, binary):
    """The prelude of the plan line's `-c` script up to the first `binary` word (O7_PRELUDE_STATEMENT statements only, joined with `; `),
    or None."""
    at = line.rfind(" -c ")
    if at < 0:
        return None
    script = line[at + 4:]
    start = script.find(binary)
    if start <= 0:
        return None
    statements = _top_level_statements(script[:start])
    if not statements or not all(O7_PRELUDE_STATEMENT.fullmatch(statement) for statement in statements):
        return None
    return "; ".join(statement.strip() for statement in statements)


def o7_shell_twin(prelude, argv, expand=True):
    """`zsh -c` argv running `argv` after `prelude`: with `expand` (a plan line's words) a word naming a shell variable is double-quoted
    (expanded), the others are quoted; without it (a status file's literal argv) every word is quoted."""
    def word(text):
        if expand and "$" in text:
            return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`") + '"'
        return shlex.quote(text)
    return ["zsh", "-c", f"{prelude}; exec " + " ".join(word(w) for w in argv)]


def o7_command_index(roots, plan=None, cwds=()):
    """{o7_path_key(report): (argv, cwd)} of every renderer process that names its report with --report: the renderer commands of each
    run_checked status file under `roots` (cwd: where its relative paths exist, _o7_resolve; None when they are absolute), then of each log
    under `roots` that records its argv on its first line (_o7_logged_commands, attempt 7b), then of each line of `plan` (plan.txt,
    absolute).  Attempt 7b: a third item (prelude, expand) when the twin runs under zsh -c -- a plan line's command naming a shell variable
    takes its script prelude (o7_script_prelude, its "$VAR" words expanded), a status file's command its recorded env (o7_env_prelude)."""
    index = {}

    def add(command, status, prelude=None, expand=True):
        report = f16_o7_shim._value(list(command[1:]), "--report")
        if report and (status is not None or pathlib.PurePath(report).is_absolute()):
            path, cwd = _o7_resolve(report, status, cwds)
            if path is not None:
                entry = (list(command), None if cwd is None else str(cwd))
                index.setdefault(o7_path_key(path), entry + (((prelude, expand),) if prelude else ()))

    for argv, status in _o7_status_commands(roots):
        for command in renderer_commands(argv):
            add(command, status, o7_env_prelude(status), expand=False)
    for argv, log in _o7_logged_commands(roots):
        for command in renderer_commands(argv):
            add(command, log)
    if plan is not None and pathlib.Path(plan).is_file():
        for line in pathlib.Path(plan).read_text(errors="replace").splitlines():
            if not line.startswith("#"):
                for command in renderer_commands(_shell_words(line)):
                    prelude = o7_script_prelude(line, command[0]) if any("$" in word for word in command) else None
                    add(command, None, prelude)
    return index


def _option_values(words, option):
    return [words[i + 1] for i, word in enumerate(words[:-1]) if word == option]


def _o7_backend_run(argv, scripts, status, cwds):
    """(name, script, out folder, rig, rest, program) of the first `zsh|bash <registry script> <.../phosphor> <out> <rig> ...` in `argv`
    (rest up to a shell operator), None without one or when its out folder does not exist."""
    for i in range(len(argv) - 4):
        script = argv[i + 1]
        known = script if script in scripts else next((s for s in scripts if script.endswith("/" + s)), None)
        if _base(argv[i]) in ("zsh", "bash") and known and _base(argv[i + 2]) == "phosphor":
            out = _o7_resolve(argv[i + 3], status, cwds)[0]
            rest = []
            for word in argv[i + 5:]:
                if SHELL_OPERATOR.match(word):
                    break
                rest.append(word)
            return (scripts[known], known, out, argv[i + 4], rest, argv[i + 2]) if out is not None and out.is_dir() else None
    return None


def o7_recorded_backends(roots, registry, cwds=(), plan=None):
    """The backend runs a status file records outside the f16_check outputs (WP EXCL): ([(folder, results-like doc)] of each `f16_check.py
    --run ... --out O` whose O holds no results.json (an aborted run), [(name, script, out folder, rig, rest, program)] of each `zsh
    <registry script> <binary> <out> <rig> ...` (a gate's control run)).  Attempt 7b: also each such backend run that a line of `plan`
    (plan.txt) starts directly -- 18.46c.OIT5-f / -g (tools/f16_activation_gate.sh order-grow) and STEPS2-20a (tools/f16_reactive_check.sh
    on a patch-run tree) were O7-MISSING."""
    scripts = {spec["script"]: name for name, spec in registry.keys.items() if spec.get("kind") == "script" and spec.get("script")}
    checks, backends = [], []
    if plan is not None and pathlib.Path(plan).is_file():
        for line in pathlib.Path(plan).read_text(errors="replace").splitlines():
            if not line.startswith("#"):
                found = _o7_backend_run(_shell_words(line), scripts, None, cwds)
                if found is not None:
                    backends.append(found)
    for argv, status in _o7_status_commands(roots):
        at = next((i for i, word in enumerate(argv) if _base(word) == "f16_check.py"), None)
        if at is not None:
            args = argv[at + 1:]
            out = f16_o7_shim._value(args, "--out")
            folder = _o7_resolve(out, status, cwds)[0] if out and "--run" in args else None
            if folder is not None and folder.is_dir() and not (folder / "results.json").is_file():
                checks.append((folder, {"family": f16_o7_shim._value(args, "--family"), "extra": _option_values(args, "--extra"),
                                        "variant": f16_o7_shim._value(args, "--variant"), "signal": f16_o7_shim._value(args, "--signal"),
                                        "keys": _option_values(args, "--only"), "validate": "--validate" in args}))
            continue
        found = _o7_backend_run(argv, scripts, status, cwds)
        if found is not None:
            backends.append(found)
    return checks, backends


O7_TWIN_FOLDER = "{O7-TWIN}"   # a command job's folder in its twin line (o7_command_jobs puts the job folder in)


def o7_twin_identity(command):
    """The twin command line of a recorded renderer command, without its binary and its `--report` (None: the command writes no report); a
    required output names O7_TWIN_FOLDER (f16_o7_shim.twin_argv), so commands that differ only in their outputs share one twin."""
    twin = f16_o7_shim.twin_argv(list(command[1:]), f"{O7_TWIN_FOLDER}/report.o7.json")
    return tuple(twin[:-2]) if twin else None


def o7_backend_roots(roots, exclude=()):
    """[(root, results)] of every f16_check output folder under `roots` (results.json beside manifest.json, with `keys`), `exclude` left out."""
    found = []
    skip = {pathlib.Path(e).resolve() for e in exclude if e is not None}
    for top in roots:
        for results in sorted(pathlib.Path(top).rglob("results.json")):
            folder = results.parent
            if folder.resolve() in skip or not (folder / "manifest.json").is_file():
                continue
            try:
                doc = json.loads(results.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and isinstance(doc.get("keys"), list) and "family" in doc:
                found.append((folder, doc))
    return found


@dataclass
class O7Job:
    """One 23.2 re-run: `script` = a script key's backend run through the O7 shim (tools/f16_o7_shim.py), whose
    twin reports 23.1 reads one by one, for every key folder of `covers` (absolute; WP EXCL: one backend re-run per key and forward, shared by
    {CHECK} and the f16_check outputs of other steps); `command` = the twin of a recorded renderer command line (WP EXCL), its one verdict
    given to every report path of `covers`."""
    key: str
    kind: str
    folder: str                    # the key folder relative to {CHECK} (family-apple9/<key>@apple9 for row 19), the same in the 23.2 run folder
    argv: list
    covers: list = field(default_factory=list)
    suffix: str = ""               # the variant suffix of the key folder (`@overflow` under --variant overflow)
    tokens: tuple = ()             # script jobs: the row's --family / --extra forward (f16_check.forwarded_tokens), given to the shim
    cwd: str = None                # command jobs: the folder of a recorded command's relative paths (None: {ROOT})
    why: str = ""                  # listed jobs: rows.json o7_binaries' reason (the job runs nothing; its covers are O7-LISTED)


def _reports_of(folder):
    return sorted(find_reports(folder))


def o7_jobs(registry, check, binary, step_dir, keys18, shim="{SHIM}", roots=(), reports=(), commands=None, cwds=(), binaries=None, base=None,
            plan=None):
    """Row 23.2 (closure round, attempt 7: the selection covers every key of row 18, not only capture_rest): `keys18` = [(key, variant[, signal,
    family[, extra, validate]])] of the invocations that write {CHECK} (Battery.o7_keys: row 18's, and the script keys of rows 19 / 22, whose
    folders are `family-apple9/<key>@apple9` and `<key>@validate`, WP EXCL).  `shim` is a path, or a callable tokens -> path (one shim per
    forward: a family-apple9 key's twin runs forced Apple9).  A script key (derived rig keys too) with any report > 0 is run again through
    its backend with `shim` as binary, its controls included.  Attempt 6's 23.1 classed 231 reports O7-MISSING: 116 script-key folders and
    3 ras1-variant folders.  WP EXCL: a capture key's report takes the twin of its own recorded command (a `command` job below: rule O7's
    --warmup 0 form); the warmed re-run of one key per scene (--warmup 64, tools/f15_chess_check.py's `--o7`) hid frames 2-63 and judged
    a key by another key's command.
    WP EXCL (owner method 1): `roots` adds a backend re-run for every script key of the f16_check outputs under them (o7_backend_roots), one
    per (key, suffix, forward) shared with {CHECK}'s, and for every backend run a status file under them records (o7_recorded_backends:
    an aborted f16_check run, a gate's control run; relative paths taken from `cwds`); `reports` (every report 23.1 classes) with `commands`
    (o7_command_index) adds one `command` job per distinct twin command line for each non-zero report no other job covers; a command of a
    binary `binaries` names (rows.json o7_binaries; o7_program_name with `base`) gets a `listed` job instead, which runs nothing.  Attempt 7b:
    `plan` (plan.txt) adds the backend runs its lines start directly (o7_recorded_backends); a recorded backend run of a binary `binaries`
    names is listed the same way (its reports O7-LISTED), not re-run with the HEAD shim."""
    jobs, seen = [], set()
    scripts = {}   # (key, suffix without family / validate, tokens) -> the gate job (its covers grow)
    for item in keys18:
        name, variant, signal, family, extra, validate = (*item, None, None, (), False)[:6]
        spec = _spec_of(registry, name)
        if spec is None:
            continue
        suffix = f16_check.variant_suffix(variant, signal, family, bool(validate))
        relative = f16_check.key_dir(check, name, suffix).relative_to(check)   # family-apple9/<key>@apple9 for a --family apple9 key
        folder = str(relative)
        if spec["kind"] == "script":
            rig = f16_check.script_rig(name, spec)
            folder_reports = _reports_of(pathlib.Path(check) / folder)
            if folder in seen or not spec.get("script") or not rig or not any((_read_allocations(p) or 0) > 0 for p in folder_reports):
                continue
            seen.add(folder)
            tokens = tuple(f16_check.forwarded_tokens(family, tuple(extra or ()), bool(validate)))   # VALIDATE_ARGS, never the layers
            _o7_script_job(jobs, scripts, name, spec, rig, folder, suffix, tokens, shim, step_dir, str(pathlib.Path(check) / folder))
    checks, backends = o7_recorded_backends(roots, registry, cwds, plan) if roots or plan else ([], [])
    for top, doc in [*o7_backend_roots(roots, exclude=(check,)), *checks]:   # WP EXCL: the script keys of every other f16_check output
        family, extra, variant, signal = doc.get("family"), tuple(doc.get("extra") or ()), doc.get("variant"), doc.get("signal")
        for name in doc["keys"]:
            spec = _spec_of(registry, name)
            if spec is None or spec["kind"] != "script" or not spec.get("script") or not f16_check.script_rig(name, spec):
                continue
            for validate in (False, True):
                suffix = f16_check.variant_suffix(variant, signal, family, validate)
                folder = f16_check.key_dir(top, name, suffix)
                if folder.is_dir():
                    break
            if not any((_read_allocations(p) or 0) > 0 for p in _reports_of(folder)):
                continue
            tokens = tuple(f16_check.forwarded_tokens(family, extra, validate))
            label = "roots/" + hashlib.sha256(str(folder).encode()).hexdigest()[:12]
            _o7_script_job(jobs, scripts, name, spec, f16_check.script_rig(name, spec), label, suffix, tokens, shim, step_dir, str(folder))
    covered = [pathlib.Path(f) for job in jobs if job.kind == "script" for f in job.covers]
    recorded, other = {}, {}
    import fnmatch
    for name, script, out, rig, rest, program in backends:   # a gate's control run of a backend: the same command through the plain shim
        if any(f == out or f in out.parents for f in covered) or not any((_read_allocations(p) or 0) > 0 for p in _reports_of(out)):
            continue
        program_name = o7_program_name(program, base or {})
        why = next((w for pattern, w in sorted((binaries or {}).items()) if fnmatch.fnmatchcase(program_name, pattern)), None)
        if why:   # attempt 7b: another binary than the HEAD builds (a patch-run tree): listed, never re-run with the HEAD shim
            other.setdefault((program_name, why), []).extend(str(r) for r in _reports_of(out))
            continue
        identity = (script, rig, tuple(rest))
        if identity in recorded:
            recorded[identity].covers.append(str(out))
            continue
        label = "rec/" + hashlib.sha256("\0".join(identity[:2] + identity[2]).encode()).hexdigest()[:12]
        given = str(shim(()) if callable(shim) else shim)
        recorded[identity] = O7Job(name, "script", label, ["zsh", script, given, str(pathlib.Path(step_dir) / label), rig, *rest], covers=[str(out)])
        jobs.append(recorded[identity])
    for (program_name, why), covered_reports in sorted(other.items()):
        jobs.append(O7Job(program_name, "listed", "", [], covers=sorted(set(covered_reports)), why=why))
    jobs += o7_command_jobs(jobs, check, binary, step_dir, reports, commands or {}, binaries, base)
    return jobs


def _o7_script_job(jobs, scripts, name, spec, rig, folder, suffix, tokens, shim, step_dir, cover):
    """One backend re-run per (key, suffix, forward): a second folder with the same identity joins the first job's covers."""
    identity = (name, suffix, tokens)
    if identity in scripts:
        scripts[identity].covers.append(cover)
        return
    given = str(shim(tokens) if callable(shim) else shim)
    out = pathlib.Path(step_dir) / folder
    script = spec["script"]   # relative: 23.2 runs in {ROOT}
    job = O7Job(name, "script", folder, ["zsh", script, given, str(out), rig], covers=[cover], suffix=suffix, tokens=tokens)
    scripts[identity] = job
    jobs.append(job)
    for control in spec.get("controls", []):
        jobs.append(O7Job(name, "script", folder, ["zsh", script, given, str(out / f"control-{control}"), rig, "--control", control],
                          suffix=suffix, tokens=tokens))


def o7_command_jobs(jobs, check, binary, step_dir, reports, commands, binaries=None, base=None):
    """WP EXCL: one `command` job per distinct twin command line (o7_twin_identity) for the non-zero reports that no script job covers and
    whose command `commands` records (o7_command_index); the others stay uncovered (23.1: O7-MISSING or O7-LISTED).  The twin runs the
    recorded program (`binary` is not used: a recorded command names its own)."""
    script_folders = [pathlib.Path(f) for job in jobs if job.kind == "script" for f in job.covers]
    listed_reports = {str(r) for job in jobs if job.kind == "listed" for r in job.covers}   # attempt 7b: listed backend runs
    import fnmatch

    by_identity, other = {}, {}
    for report in sorted(pathlib.Path(r) for r in reports):
        if (_read_allocations(report) or 0) <= 0 or any(f in report.parents for f in script_folders) or str(report) in listed_reports:
            continue
        entry = commands.get(o7_path_key(report)) or (None, None)
        command, cwd = entry[0], entry[1]
        prelude, expand = entry[2] if len(entry) > 2 else (None, True)
        if command and binaries:   # another binary than the HEAD builds: named in rows.json o7_binaries, no twin
            program = o7_program_name(command[0], base or {})
            why = next((w for pattern, w in sorted(binaries.items()) if fnmatch.fnmatchcase(program, pattern)), None)
            if why:
                other.setdefault((program, why), []).append(str(report))
                continue
        twin = o7_twin_identity(command) if command else None
        if twin is not None:
            by_identity.setdefault((cwd, prelude or "", expand, command[0], *twin), []).append(str(report))
    found = []
    for (cwd, prelude, expand, program, *twin), covered in by_identity.items():
        digest = hashlib.sha256("\0".join([cwd or "", program, *twin] + ([prelude] if prelude else [])).encode()).hexdigest()[:12]
        out = pathlib.Path(step_dir) / "cmd" / digest
        twin = [word.replace(O7_TWIN_FOLDER, str(out)) for word in twin]
        argv = [program, *twin, "--report", str(out / "report.o7.json")]
        found.append(O7Job(digest, "command", f"cmd/{digest}", o7_shell_twin(prelude, argv, expand) if prelude else argv, covers=covered, cwd=cwd))
    for (program, why), covered in sorted(other.items()):
        found.append(O7Job(program, "listed", "", [], covers=covered, why=why))
    return found


def o7_classes(jobs, check, rerun, controls=None, listed=None, base=None, expected=None):
    """23.1's lookups from a 23.2 run: ({} -- no capture re-run since WP EXCL, the form allocations() still reads --, {absolute report path:
    (class, detail) of its twin, o7_twin_verdict} of the script jobs (each covered key folder's reports, by their path inside it) and of the
    command jobs).  7c 23.2: a script report whose backend re-run wrote it again without passing the O7 shim (no twin report, no twin log:
    the process was not the shimmed HEAD binary, e.g. tools/f16_absence.py's F16_BASE_BINARY run) is O7-LISTED when rows.json `o7_listed`
    (`listed`, o7_report_name with `base`) names it; a shimmed run keeps its twin verdict whatever its name."""
    import fnmatch

    def outside_shim(cover, report, out):
        if not listed or base is None:
            return None
        rerun_report = out / report.relative_to(cover)
        twin = f16_o7_shim.twin_report(rerun_report)
        if not rerun_report.is_file() or pathlib.Path(twin).exists() or pathlib.Path(f16_o7_shim.twin_log(twin)).exists():
            return None
        name = o7_report_name(report, base)
        reason = next((why for pattern, why in sorted(listed.items()) if fnmatch.fnmatchcase(name, pattern)), None)
        return ("O7-LISTED", f"rows.json o7_listed (re-run outside the O7 shim): {reason}") if reason else None

    folders, paths = {}, {}
    for job in jobs:
        if job.kind == "listed":
            for report in job.covers:
                paths[str(report)] = ("O7-LISTED", f"rows.json o7_binaries: {job.key}: {job.why}")
        elif job.kind == "command":
            twin = pathlib.Path(rerun) / job.folder / "report.o7.json"
            facts = {}
            verdict = o7_expected_report(o7_twin_verdict(twin, f16_o7_shim.twin_log(twin), facts=facts), job.covers, expected, base, facts)
            for report in job.covers:
                paths[str(report)] = verdict
        elif job.covers or "--control" not in job.argv:   # a key's gate job: its out folder holds its controls' outputs (control-<name>/)
            out = pathlib.Path(rerun) / job.folder
            for cover in job.covers or [str(pathlib.Path(check) / job.folder)]:
                for report in _reports_of(cover):
                    paths[str(report)] = outside_shim(cover, report, out) or _o7_twin_expected(
                        f16_o7_shim.twin_report(out / report.relative_to(cover)), job, report.relative_to(cover), controls)
    return folders, paths


# --- outputs (A10) --------------------------------------------------------------------------------------------------------------------
def row_verdict(records):
    if not records:
        return "NOT-RUN"
    verdicts = {r.verdict for r in records}
    for name in ("FAIL", "BUSY"):
        if name in verdicts:
            return "FAIL"
    return "OPEN-OWNER" if "OPEN-OWNER" in verdicts else ("MANUAL" if "MANUAL" in verdicts else "PASS")


def write_outputs(ctx, manifest=EMPTY_MANIFEST):
    """summary.json and table.md, rewritten from steps.txt (the union of all invocations) at the end of every invocation."""
    out = ctx.out
    newest = {}
    for record in read_steps(out):
        newest[record.id] = record
    by_row = {}
    for record in newest.values():
        by_row.setdefault(record.row, []).append(record)
    binary = {}
    hashes = out / "binary.sha256"
    if hashes.is_file():
        for label, line in zip(("phosphor", "metallib", "archive", "debug"), hashes.read_text().splitlines()):
            binary[label] = {"sha256": line[:64], "path": line[66:]}
    rows = [{"row": r, "origin": ROW_ORIGINS[r], "title": ROW_TITLES[r], "steps": [x.id for x in by_row.get(r, [])],
             "exits": [x.exit for x in by_row.get(r, [])], "verdict": row_verdict(by_row.get(r, [])), "folder": str(out / "rows" / f"{r:02d}")}
            for r in range(27)]
    owners = {}
    owner_file = out / "owners.jsonl"
    if owner_file.is_file():
        for line in owner_file.read_text().splitlines():
            item = json.loads(line)
            if newest.get(item["id"]) is not None and newest[item["id"]].verdict == "OPEN-OWNER" and manifest.owner_answers.get(item["owner"]) is None:
                owners.setdefault(item["owner"], set()).add(item["row"])
    owner_open = {k: sorted(v) for k, v in sorted(owners.items())}
    manual = [{"id": r.id, "name": r.name} for r in newest.values() if r.verdict == "MANUAL"]
    pending = []
    completeness_runs = [r for r in newest.values() if r.id == "18.C"]
    if completeness_runs:
        detail = _json(step_folder(out, "18.C", completeness_runs[-1].k) / "completeness.json")
        pending = (detail or {}).get("pending", [])
    steps = [{"id": r.id, "row": r.row, "run": r.k, "exit": r.exit, "verdict": r.verdict, "name": r.name} for r in newest.values()]
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"rows": rows, "steps": steps, "owner_open": owner_open, "manual": manual, "pending_keys": pending,
                                                  "markers": list(manifest.markers), "binary": binary}, indent=2) + "\n")
    head = (f"phosphor {binary['phosphor']['sha256'][:16]}..., metallib {binary['metallib']['sha256'][:16]}..., archive {binary['archive']['sha256'][:16]}..."
            if len(binary) >= 3 else "binary.sha256: not recorded yet")
    lines = [f"# F16 final battery: {out}", "", head, "", "| row | origin | steps (ids) | exits | verdict | folder |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['row']} {r['title']} | {r['origin']} | {' '.join(r['steps']) or '-'} | {' '.join(map(str, r['exits'])) or '-'} | {r['verdict']} | {r['folder']} |")
    lines += ["", "## Open owner items"] + ([f"- {k}: rows {v}" for k, v in owner_open.items()] or ["- none"])
    lines += ["", "## Manual steps"] + ([f"- {m['id']}: {m['name']}" for m in manual] or ["- none"])
    lines += ["", "## Pending keys"] + ([f"- {p}" for p in pending] or ["- none"])
    lines += ["", "## Manifest coverage"] + ([f"- {brief} {sid} {cls}: {why}" for brief, sid, cls, why in manifest.coverage] or ["- none"])
    markers = []
    for name in manifest.markers:
        recorded = out / "markers" / name / "binary.sha256"
        first = recorded.read_text().splitlines()[:1] if recorded.is_file() else []
        markers.append(f"- {name} {manifest.marker_specs.get(name, {}).get('commit', '-')} {first[0][:64] if first else 'not built'}")
    lines += ["", "## Markers"] + (markers or ["- none"])
    (out / "table.md").write_text("\n".join(lines) + "\n")


# --- builtins and actions registries (their bodies follow in the part of the file that holds the rows) ------------------------------------
BUILTINS = {}
ACTIONS = {}


def builtin(name):
    def register(function):
        BUILTINS[name] = function
        return function
    return register


def action(name):
    def register(function):
        ACTIONS[name] = function
        return function
    return register


def _nearest_existing(path):
    path = pathlib.Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def shebang_interpreter(path):
    """`zsh` for `#!/bin/zsh` / `#!/usr/bin/env zsh`, `bash` otherwise (line 1 of the script)."""
    try:
        first = pathlib.Path(path).read_text().splitlines()[0]
    except (OSError, IndexError):
        return "bash"
    return "zsh" if re.search(r"\bzsh\b", first) else "bash"


def command_step(sid, name, argv, **kw):
    return Step(id=sid, row=int(sid.split(".")[0]), name=name, argv=list(argv), **kw)


def builtin_step(sid, name, builtin_name, **kw):
    return Step(id=sid, row=int(sid.split(".")[0]), name=name, kind="builtin", builtin=builtin_name, lock="builtin", **kw)


def pause_step(sid):
    return command_step(sid, "battery pause", ["python3", "-I", "{PHASE}/tools/battery_pause.py", *PAUSE_ARGS])


# --- the battery -----------------------------------------------------------------------------------------------------------------------
ROW_BUILDERS = {}


def row_builder(row):
    def register(function):
        ROW_BUILDERS[row] = function
        return function
    return register


class Battery:
    def __init__(self, ctx, runner=None, query=None, read_brief=None, clock=None, registry=None, manifest=EMPTY_MANIFEST, options=None):
        self.ctx = ctx
        self.runner = runner or default_runner
        self.query = query or default_query
        self._read_brief = read_brief
        self.clock = clock or datetime.now
        self._registry = registry
        self.manifest = manifest
        self.options = options or Options()
        self.disk_free = lambda path: shutil.disk_usage(path).free
        self.planned = []
        self.current = None
        self.current_attempt = None
        self.note = ""
        self._partition = None
        self.building = []        # brief 46a2: the markers this plan builds in row 1.8
        self.watch_set = None     # brief 46a2: the gpu_process_watch set the 0.3 process_set checks use (None = the driver's own copy, load_set())
        self.delta = None         # closure round: (base, head, paths) of a binary-neutral tree delta since the root's commit (step 0.8)

    def partition(self, row):
        """The invocations of row 18 / 19 / 22: the manifest's (selectors resolved) when set, else A6a's defaults; computed once, before any select
        mutates the registry (B4)."""
        if self._partition is None:
            self._partition = resolve_partitions(self.registry, self.manifest.partition, self.manifest.exclusions)
        return self._partition[str(row)]

    # -- queries ---------------------------------------------------------------------------------------------------------------------
    def git(self, *args, cwd=None):
        base = str(cwd or self.ctx.phase)
        return self.query(["git", "-C", base, *args], base, QUERY_TIMEOUT)

    def head_sha(self):
        recorded = self.ctx.out / "head.txt"
        if recorded.is_file():
            return recorded.read_text().strip()
        code, text = self.git("rev-parse", "HEAD")
        if code != 0 or not text.strip():
            raise UsageError(f"git rev-parse HEAD failed in {self.ctx.phase}")
        return text.strip()

    def main_checkout(self):
        code, text = self.git("worktree", "list", "--porcelain")
        for line in text.splitlines():
            if line.startswith("worktree "):
                return line[len("worktree "):].strip()
        raise UsageError("git worktree list printed no main checkout")

    def read_brief(self, ticket, branch="phase/f16"):
        if self._read_brief is not None:
            return self._read_brief(ticket)
        code, text = self.git("show", f"{branch}:.scratch/f16/briefs/{ticket}.md")
        if code != 0:
            raise PlanError(f"cannot read the brief of ticket {ticket} at {branch}")
        try:
            return f16_brief.parse_text(text)
        except f16_brief.BriefError as error:
            raise PlanError(f"brief {ticket}: {error}") from error

    @property
    def registry(self):
        if self._registry is None:
            try:
                self._registry = f16_check.load_registry(self.ctx.phase / "tools" / "f16_keys")
            except f16_check.RegistryError as error:
                raise UsageError(f"key registry: {error}") from error
        return self._registry

    def root_state(self):
        """The recorded HEAD of an existing battery root (A2; the last binary-neutral advance of heads.jsonl), None when the root does not exist yet."""
        if not self.ctx.root.exists():
            return None
        recorded = self.latest_head() if (self.ctx.out / "head.txt").is_file() else ""
        code, text = self.git("rev-parse", "HEAD", cwd=self.ctx.root)
        if code != 0 or not recorded or text.strip() != recorded:
            raise UsageError(f"battery root {self.ctx.root} exists but is not a worktree at the recorded head ({recorded or 'no head.txt'})")
        return recorded

    def latest_head(self):
        """The commit the battery root is at: the last line of {O}/heads.jsonl (a binary-neutral advance), else head.txt, else HEAD."""
        heads = self.ctx.out / "heads.jsonl"
        if heads.is_file():
            lines = [line for line in heads.read_text().splitlines() if line.strip()]
            if lines:
                return json.loads(lines[-1])["head"]
        return self.head_sha()

    def root_commit(self):
        return self.latest_head()

    def patch_cache(self):
        return f16_patch_build.PatchCache(self.ctx.phase, self.ctx.phase / PATCH_CACHE, self.main_checkout(), INPUT_LINKS, SPONZA_DIR,
                                          holder="battery")

    def patch_file(self, rel):
        """A patch-run's patch in the manifest folder the battery reads (tools/f16_battery/patches/<name>.patch)."""
        return pathlib.Path(self.ctx.manifest_dir or self.ctx.phase / "tools" / "f16_battery") / "patches" / rel[len(PATCH_DIR):]

    def check_code_paths(self):
        """A later invocation runs on the SAME binary (review F20; closure round, attempt 7: the binary sha256 is the identity criterion): it
        refuses when a binary-relevant path (tools/f16_patch_build.py binary_relevant: src, shaders, CMake, tests, bench, assets, the C/C++
        build inputs under tools/) changed between the root's commit (heads.jsonl, else head.txt) and HEAD.  A binary-neutral delta is returned
        as (base, head, paths); `run` moves the root to HEAD (advance_root) and step 0.8 logs it."""
        self.delta = None
        if not (self.ctx.out / "head.txt").is_file():
            return None
        base = self.latest_head()
        code, text = self.git("rev-parse", "HEAD")
        head = text.strip()
        if code != 0 or not HEX40.match(head):
            raise UsageError(f"git rev-parse HEAD failed in {self.ctx.phase}")
        if head == base:
            return None
        code, text = self.git("diff", "--name-only", base, head)
        if code != 0:
            raise UsageError(f"git diff {base[:12]} {head[:12]} failed: {text.strip()[:200]}")
        paths = [p for p in text.splitlines() if p.strip()]
        relevant = [p for p in paths if f16_patch_build.binary_relevant(p)]
        if relevant:
            raise UsageError(f"binary-relevant paths changed since the battery root's commit {base[:12]} (the battery stays on its binary): "
                             + ", ".join(relevant[:20]) + (f" and {len(relevant) - 20} more" if len(relevant) > 20 else ""))
        self.delta = (base, head, paths)
        return self.delta

    def advance_root(self):
        """`run` with a binary-neutral delta: the battery root moves to HEAD (`git checkout --detach`: only binary-neutral files change, the
        builds stay), {O}/heads.jsonl records it with the binary identity, and step 0.8 logs it.  Returns the delta or None."""
        delta = self.check_code_paths()
        if delta is None or not self.ctx.root.exists():
            return None
        base, head, paths = delta
        code, text = self.git("rev-parse", "HEAD", cwd=self.ctx.root)
        if code != 0 or text.strip() != base:
            raise UsageError(f"battery root {self.ctx.root} is at {text.strip() or 'nothing'}, its recorded commit is {base}")
        code, text = self.git("checkout", "-q", "--detach", head, cwd=self.ctx.root)
        if code != 0:
            raise UsageError(f"git checkout --detach {head} in {self.ctx.root} failed: {text.strip()[:300]}")
        entry = {"head": head, "from": base, "paths": paths, "binary_sha256": read_sha(self.ctx.out),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with open(self.ctx.out / "heads.jsonl", "a") as handle:
            handle.write(json.dumps(entry) + "\n")
        self.delta = delta
        return delta

    def check_quiet(self):
        """Row 24 (timing) runs LAST and alone: no heavy_lock holder or waiter (a build holds weight 1, a GPU run weight 2) and no build
        process (ninja, cmake --build, clang, metal) on the machine.  Raises UsageError naming what is active; an unreadable status refuses too."""
        code, text = self.query(["python3", "-I", str(self.ctx.phase / "tools" / "heavy_lock.py"), "status"], str(self.ctx.phase), QUERY_TIMEOUT)
        try:
            status = json.loads(text)
        except ValueError:
            status = None
        if code != 0 or not isinstance(status, dict):
            raise UsageError(f"row 24 refused: heavy_lock.py status is unreadable (exit {code}): {text.strip()[:200]}")
        busy = [f"{h.get('holder')} (weight {h.get('weight')})" for h in status.get("holders") or []]
        busy += [f"waiting {w.get('holder')} (pid {w.get('pid')})" for w in status.get("pending") or []]
        if busy:
            raise UsageError("row 24 refused: heavy_lock is in use (timing runs alone, after every build and GPU row): " + ", ".join(busy))
        code, text = self.query(["ps", "-axo", "pid=,ppid=,comm=,args="], str(self.ctx.phase), QUERY_TIMEOUT)
        if code != 0:
            raise UsageError(f"row 24 refused: ps failed (exit {code})")
        parent = {}
        for line in text.splitlines():
            words = line.split()
            if len(words) >= 2 and words[0].isdigit() and words[1].isdigit():
                parent[int(words[0])] = int(words[1])
        mine, pid = set(), os.getpid()
        while pid and pid not in mine:   # the battery's own ancestors (a wrapper that holds a lock for it) never block it
            mine.add(pid)
            pid = parent.get(pid, 0)
        builds = [line.strip()[:160] for line in text.splitlines() if BUILD_PROCESS.search(line)
                  and not (line.split() and line.split()[0].isdigit() and int(line.split()[0]) in mine)]
        if builds:
            raise UsageError("row 24 refused: build processes are running: " + "; ".join(builds[:5]))

    def check_row24(self):
        if not any(r.id == "25.2" and r.verdict == "PASS" for r in read_steps(self.ctx.out)):
            raise UsageError("row 24 refused: no PASS line of step 25.2 in steps.txt (its --fat needs the floor archive: run row 25 first)")
        floor = self.ctx.root / "build/archive-floor/shaders/phosphor-archive.metallib"
        if not floor.is_file():
            raise UsageError(f"row 24 refused: the floor archive {floor} does not exist")

    # -- placeholders ----------------------------------------------------------------------------------------------------------------
    def check_for(self, row, strict):
        """The {CHECK} folder of a row: row 18 its own attempt, rows 19-23 the attempt of the newest completeness line."""
        return resolve_check(self.ctx.out, row, strict, self.current_attempt, 18 in selected_rows(self.options))

    def ctx_for(self, step):
        """The Context a step expands with: a marker step names its marker's tree (R13), a patch-run's run its patch tree, every other step the battery's."""
        if step.args.get("patch_root"):
            return Context(self.ctx.out, self.ctx.phase, self.ctx.manifest_dir, None, patch_root=step.args["patch_root"], base_root=step.args["base_root"])
        if step.marker:
            return Context(self.ctx.out, self.ctx.phase, self.ctx.manifest_dir, step.marker)
        return self.ctx

    def expand(self, step, k=None, strict=False):
        return expand_argv(step.argv, self.ctx_for(step), step.id, k, strict, self.check_for(step.row, strict))

    def expand_arg(self, text, step, k, folder):
        """An action argument: {STEP} is the folder of the run that is finishing."""
        text = text.replace("{STEP}", str(folder))
        return expand_text(text, self.ctx_for(step), step.id, k, True, self.check_for(step.row, True))

    def now(self):
        return self.clock().strftime("%H:%M:%S")

    # -- markers (B4) ----------------------------------------------------------------------------------------------------------------
    def marker_selection(self):
        """The markers row 1.8 builds, in markers.json order: `required` = those some required marker step or gates-map entry of the whole manifest
        uses, `all` = every marker."""
        specs = self.manifest.marker_specs
        return [name for name in self.manifest.markers if self.options.markers == "all" or specs[name]["required"]]

    def marker_built(self, name):
        """A marker counts as built when this invocation plans its 1.8 build or its binary.sha256 exists."""
        return name in self.building or (self.ctx.out / "markers" / name / "binary.sha256").is_file()

    def marker_verified(self, name):
        """The marker's binary.sha256 exists, names its Release binaries (and its Debug binary when a step needs it) and every line still hashes."""
        record = self.ctx.out / "markers" / name / "binary.sha256"
        if not record.is_file():
            return False
        lines = [line for line in record.read_text().splitlines() if line.strip()]
        paths = [line[66:] for line in lines]
        if not any(p.endswith("/phosphor-archive.metallib") for p in paths):
            return False
        if self.manifest.marker_specs[name]["debug"] and not any(p.endswith("/build/debug/phosphor") for p in paths):
            return False
        try:
            check_resume(record.parent)
        except UsageError:
            return False
        return True

    def marker_root_state(self, name, commit):
        """The commit of an existing marker root (it must equal the marker's commit, else a usage error as 46a's root_state), None when absent."""
        root = Context(self.ctx.out, self.ctx.phase, self.ctx.manifest_dir, name).marker_root()
        if not root.exists():
            return None
        code, text = self.git("rev-parse", "HEAD", cwd=root)
        if code != 0 or text.strip() != commit:
            raise UsageError(f"marker root {root} exists but is not a worktree at {commit} ({text.strip() or 'git failed'})")
        return commit

    def marker_presets_tool(self, commit, placeholder=True):
        """The user-presets tool of a marker build: the marker tree's own, or the phase's when the commit predates it (pre-f15-cache: an F15
        commit plus the F16-B0 CMakePresets.json, whose hidden base presets the phase tool's presets inherit)."""
        code, _ = self.git("cat-file", "-e", f"{commit}:{MARKER_PRESETS_TOOL}")
        if placeholder:
            return f"{{MROOT}}/{MARKER_PRESETS_TOOL}" if code == 0 else f"{{ROOT}}/{MARKER_PRESETS_TOOL}"
        return None if code == 0 else self.ctx.phase / MARKER_PRESETS_TOOL

    def marker_build_items(self):
        if not self.building:
            return [f"# 1.8 not planned: no marker to build (--markers {self.options.markers})"]
        items = []
        for name in self.building:
            items += self.marker_steps(name)
        return items

    def marker_steps(self, name):
        """B4 1.8: the steps that build one marker tree (worktree, presets, configure, build, link, hashes, and the Debug build when a step needs it)."""
        spec = self.manifest.marker_specs[name]
        prefix = f"1.8.{name}"

        def make(number, label, argv, **kw):
            return command_step(f"{prefix}.{number}", f"marker {name}: {label}", argv, fatal=True, marker=name, **kw)

        def builtin_of(number, label, builtin_name):
            return builtin_step(f"{prefix}.{number}", f"marker {name}: {label}", builtin_name, fatal=True, marker=name)

        existing = self.marker_root_state(name, spec["commit"])
        if existing and self.marker_verified(name):   # closure round: prebuilt (or reused from attempt 6) and still hashing to its record
            return [f"# {prefix} skipped: marker root at {existing}, binary.sha256 verifies (prebuild)"]
        items = [f"# {prefix}.1 skipped: marker root exists at {existing}" if existing else
                 make(1, "worktree", ["git", "-C", "{PHASE}", "worktree", "add", "--detach", "{MROOT}", spec["commit"]], cwd="{PHASE}")]
        items += [make(2, "user presets", ["python3", "-I", self.marker_presets_tool(spec["commit"]), "--worktree", "{MROOT}"], cwd="{MROOT}"),
                  make(3, "configure f16-reference", ["cmake", "--preset", "f16-reference"], cwd="{MROOT}"),
                  make(4, "build", [f"{{HEAVY:marker-{name}}}", "cmake", "--build", "{MROOT}/build/f16-reference", "-j", MARKER_BUILD_JOBS,
                                    "--target", *MARKER_BUILD_TARGETS], cwd="{MROOT}", disk_gib=DISK_BUILD_GIB),
                  builtin_of(5, "release link", "marker-links"), builtin_of(6, "binary hashes", "marker-hashes")]
        if spec["debug"]:
            configure = ["{MROOT}" if word == "{ROOT}" else word for word in _configure_argv("{MDEBUG}", "Debug")]
            items += [make(7, "configure Debug", configure, cwd="{MROOT}"),
                      make(8, "build Debug", [f"{{HEAVY:marker-{name}-debug}}", "cmake", "--build", "{MDEBUG}", "-j", MARKER_BUILD_JOBS], cwd="{MROOT}",
                           disk_gib=DISK_BUILD_GIB),
                      builtin_of(9, "debug binary hash", "marker-hash-debug")]
        return items

    @staticmethod
    def used_markers(plan):
        """The markers the planned manifest steps use (the 1.8 build steps carry their marker too: they are not users), in plan order."""
        names = []
        for item in plan:
            if isinstance(item, Step) and item.marker and not item.id.startswith("1.8.") and item.marker not in names:
                names.append(item.marker)
            if isinstance(item, Step) and item.args.get("base_marker") and item.args["base_marker"] not in names:   # a patch-run's base
                names.append(item.args["base_marker"])
        return names

    # -- the plan --------------------------------------------------------------------------------------------------------------------
    def clip_passed(self, step_id, attempt):
        """The newest steps.txt line of `step_id` whose name ends ` a<attempt>` is PASS (46a's attempt suffix)."""
        records = [r for r in read_steps(self.ctx.out) if r.id == step_id and r.name.endswith(f" a{attempt}")]
        return bool(records) and records[-1].verdict == "PASS"

    def clip_items(self, step):
        """A clip entry (R4 / R5): its pause and run, or, when every clip step of its subdir PASSed in the previous attempt, a link of that folder."""
        subdir, out = step.args["subdir"], self.ctx.out
        previous = next_attempt(out) - 1
        peers = [s for steps in self.manifest.steps.values() for s in steps if s.kind == "composite" and s.args.get("composite") == "clip"
                 and s.args["subdir"] == subdir]
        linked = (step.row == 18 and previous >= 1 and (out / "f16-check" / f"a{previous}" / subdir).exists()
                  and all(self.clip_passed(peer.id, previous) for peer in peers))
        if not linked:
            return clip_run_steps(step)
        if peers[0].id != step.id:
            return [f"# {step.id} skipped: {subdir} linked from a{previous}"]
        return [builtin_step(step.id, step.name, "link-clip", args={"prev": previous, "subdir": subdir, "uses_check": True},
                             plan_text=f"link-clip a{previous}/{subdir}", owner=step.owner, source=step.source)]

    def manifest_items(self, step):
        """The plan items of one manifest step: itself, its parts (validate split, clip), or the `skipped` line of a marker that is not built."""
        if step.marker and not self.marker_built(step.marker):
            return [f"# {step.id} skipped: marker {step.marker} not built (--markers all)"]
        if step.kind != "composite":
            return [dataclasses.replace(step)]
        if step.args["composite"] == "f16-run":
            return f16_run_parts(step, self.registry)
        if step.args["composite"] == "patch-run":
            base = step.args["base"]
            if base != "root" and not self.marker_built(base):
                return [f"# {step.id} skipped: base marker {base} not built (--markers all)"]
            commit = self.root_commit() if base == "root" else self.manifest.marker_specs[base]["commit"]
            return patch_run_steps(step, self.ctx, commit)
        return self.clip_items(step)

    def hook(self, row, phase, quiet=False):
        """The manifest steps of a hook (R11); without any, the line `# <row>.<phase>: no manifest steps` unless `quiet` (46a's plan text is unchanged)."""
        items = []
        for step in self.manifest.steps.get((row, phase), []):
            items += self.manifest_items(step)
        return items if items or quiet else [f"# {row}.{phase}: no manifest steps"]

    def o7_scope(self, check):
        """(reports, roots, commands) of row 23 (WP EXCL): every report 23.1 classes (find_reports under rows 1-21 and 25, build/f16-gate* and
        {CHECK}), those folders, and the recorded renderer commands (o7_command_index over them and {OUT}/plan.txt).  Attempt 7b widened the
        rows from 8-21 (rows 1, 6, 7 and 25 hold engine reports too).  Left out: rows/22 (its own folders are the API / RT shader-validated
        re-runs of row-18 keys -- the same renderer commands under the validation layers, whose O7 the row-18 twins judge; its script keys
        write their @validate folders under {CHECK}, which is in), rows/23 (23.2's own twins), rows/24 (timing) and rows/26 (closure)."""
        ctx = self.ctx
        rows = [*range(1, 22), 25]
        roots = [ctx.out / "rows" / f"{n:02d}" for n in rows] + sorted(ctx.root.glob("build/f16-gate*")) + ([check] if check is not None else [])
        reports = set()
        for top in roots:
            reports |= find_reports(top)   # attempt 7b: by content too (find_reports)
        return sorted(reports), roots, o7_command_index(roots, ctx.out / "plan.txt", cwds=(ctx.root,))

    def o7_keys(self):
        """[(key, variant, signal, family, extra, validate)] of every invocation that writes {CHECK}: row 18's partition, the manifest's f16-runs
        with out row18 and (WP EXCL: their script keys write `family-apple9/` and `@validate` folders there too) the script keys of rows 19 / 22."""
        invocations = list(self.partition(18))
        invocations += [s.args["inv"] for steps in self.manifest.steps.values() for s in steps if s.args.get("out") == "row18" and s.args.get("inv") is not None]
        items = [(name, inv.variant, inv.signal, inv.family, tuple(inv.extras), inv.validate) for inv in invocations for name in inv.only]
        for row in (19, 22):
            for inv in self.partition(row):
                if inv.api_only or inv.shader_rt:
                    continue   # own {STEP} folders, not {CHECK}
                items += [(name, inv.variant, inv.signal, inv.family, tuple(inv.extras), inv.validate) for name in inv.only
                          if (_spec_of(self.registry, name) or {}).get("kind") == "script"]
        return items

    def check_plan_partitions(self, rows, steps):
        """B4: every row-18 / 19 / 22 invocation and every f16-run with out row18 of the plan through check_partition together."""
        invocations = [inv for row in (18, 19, 22) if row in rows for inv in self.partition(row)]
        invocations += [s.args["inv"] for s in steps if s.args.get("out") == "row18" and s.args.get("inv") is not None]
        if invocations:
            check_partition(self.registry, invocations)
        problems = []   # decision D1: every shader-validated capture carries --no-pipeline-archive and --pipeline-sync
        for inv in [*invocations, *(s.args["inv"] for s in steps if s.args.get("inv") is not None)]:
            problems += [f"{inv.step_id}: {p}" for p in validate_flag_problems(self.registry, inv)]
        if problems:
            raise PlanError("; ".join(dict.fromkeys(problems)))

    def build_plan(self):
        rows = selected_rows(self.options)
        explicit = bool(self.options.rows)
        self.building = self.marker_selection() if 1 in rows else []
        files = len(self.manifest.files)
        plan = [f"# manifest: {self.ctx.manifest_dir} ({files} files)" if files else f"# manifest: none at {self.ctx.manifest_dir} (A6a defaults)"]
        skip_line = "# row 24 skipped: separate invocation (zsh tools/f16_battery.sh OUT --row 24)"
        skip_done = explicit or (self.options.from_row is not None and self.options.from_row > 24)
        for row in rows:
            if not skip_done and row > 24:
                plan.append(skip_line)
                skip_done = True
            plan.append(f"# row {row}: {ROW_TITLES[row]}")
            if row not in (0, 1, 18):   # row 1 has no root before 1.1 (R11); row 18 consults its pre hook after 18.pre0
                plan += self.hook(row, "pre", quiet=True)
            builder = ROW_BUILDERS.get(row)
            plan += builder(self) if builder else []
            if row != 0:
                plan += self.hook(row, "post", quiet=row == 24)
            if row in PAUSE_ROWS:
                plan.append(pause_step(f"{row}.pause"))
        if not skip_done:
            plan.append(skip_line)
        if self.options.steps:   # battery triage 2026-12-03: a targeted rerun keeps rows 0-1 (preflight, build) and the named steps
            full = [item for item in plan if isinstance(item, Step)]
            self.check_plan_partitions(rows, full)
            wanted = set(self.options.steps)
            missing = sorted(wanted - {s.id for s in full})
            if missing:
                raise UsageError(f"--step: not in the plan: {', '.join(missing)}")
            keep_rows = {s.row for s in full if s.id in wanted}
            whole = set(self.options.rows) | ({r for r in range(self.options.from_row, 27) if r != 24} if self.options.from_row is not None else set())
            plan = [item for item in plan if not isinstance(item, Step) or item.row in (0, 1) or item.row in whole or item.id in wanted
                    or (item.id == f"{item.row}.pause" and item.row in keep_rows)]
            markers = set(self.used_markers(plan))   # the 1.8 builds of markers no named step uses are dropped
            plan = [item for item in plan if not (isinstance(item, Step) and item.id.startswith("1.8.") and item.marker not in markers)]
            self.building = [name for name in self.building if name in markers]
        if getattr(self, "delta", None):   # closure round: the binary-neutral tree delta of this invocation, logged first
            plan.insert(1, builtin_step("0.8", "tree delta (binary-neutral, same binary)", "tree-delta", fatal=True,
                                        args={"base": self.delta[0], "head": self.delta[1], "paths": list(self.delta[2])}))
        used = self.used_markers(plan)
        if used:   # B4 0.5: planned ONLY when a planned step uses a marker, between 0.4 and 0.6
            at = next(i for i, item in enumerate(plan) if isinstance(item, Step) and item.id == "0.4")
            plan.insert(at + 1, builtin_step("0.5", "marker sources", "markers", fatal=True, args={"names": used}))
        steps = [item for item in plan if isinstance(item, Step)]
        if not self.options.steps:   # a targeted rerun checked the partitions on the whole plan above
            self.check_plan_partitions(rows, steps)
        for step in steps:
            self.finalize(step)
        if not self.options.steps and not explicit:
            # a resumed plan (--from N) may name steps of earlier rows that already ran in this OUT
            earlier = {r.id for r in read_steps(self.ctx.out)} if self.options.from_row is not None and (self.ctx.out / "steps.txt").is_file() else set()
            self.check_step_references(steps, earlier)
        self.planned = steps
        return plan

    @staticmethod
    def check_step_references(steps, earlier=frozenset()):
        """Attempt 7 (2026-12-15, row 2.46c.LINUX-36-lx2 failed with "no PASS run of 30.lx1"): on a whole plan every `{STEP of <row>.<id>}`
        a step's words carry names a planned step; a reference to nothing refuses the plan instead of failing its step at run time."""
        planned = {step.id for step in steps} | set(earlier)
        bad = []
        for step in steps:
            for text in _texts({"argv": list(step.argv), "args": step.args}):
                for found in STEP_OF_REF.finditer(str(text)):
                    wanted = f"{found.group(1)}.{found.group(2)}"
                    if wanted not in planned:
                        bad.append(f"{step.id} -> {wanted}")
        if bad:
            raise UsageError("{STEP of ...} names no planned step: " + ", ".join(sorted(set(bad))))

    def finalize(self, step):
        if step.kind == "command":
            # decision D1 on every command step, the built-in rows included (check-manifest sees only the manifest's steps)
            problems = [*shader_validation_problems(step), *sv_script_problems(step, self.ctx.phase)]
            if problems:
                raise PlanError(f"{step.id}: " + "; ".join(problems))
            argv = self.expand(step)
            step.lock = validate_step(dataclasses.replace(step, argv=argv), read_brief=lambda ticket: self.read_brief(ticket))
            step.hold = None if step.row in GPU_HOLD_EXEMPT_ROWS else gpu_hold(argv, step.declared_lock)
        elif step.kind == "gate-direct":
            head = self.head_sha()
            brief = self.read_brief(step.args["ticket"], branch=head)
            gate = next((g for g in brief["gates"] if g["id"] == step.args["gate"]), None)
            if gate is None:
                raise PlanError(f"{step.id}: ticket {step.args['ticket']} has no gate {step.args['gate']}")
            probe = dataclasses.replace(step, kind="command", argv=list(gate["cmd"]), declared_lock="self")
            if validate_step(probe) != "self":
                raise PlanError(f"{step.id}: direct gate {gate['id']} is not a self-locking command")
            step.lock = "self"
            holds = {gpu_hold(list(command), "self") for command in (gate["cmd"], gate["control"]["cmd"])} - {None}
            if len(holds) > 1:
                raise PlanError(f"{step.id}: direct gate {gate['id']} and its control need different GPU holds {sorted(holds)}")
            step.hold = None if step.row in GPU_HOLD_EXEMPT_ROWS or not holds else holds.pop()

    def plan_line(self, step):
        if step.plan_text is not None:
            return f"{step.id} {step.lock} {step.plan_text}"
        if step.kind == "builtin":
            return f"{step.id} builtin {step.builtin}"
        if step.kind == "gate-direct":
            return f"{step.id} gate-direct {step.args['ticket']} {step.args['gate']}"
        if step.kind == "manual":
            return f"{step.id} manual {step.name}"
        return f"{step.id} {step.lock} {' '.join(self.expand(step))}"

    def render_plan(self, plan):
        lines = [item if isinstance(item, str) else self.plan_line(item) for item in plan]
        steps = [i for i in plan if isinstance(i, Step)]
        rows = sorted({s.row for s in steps})
        spans, start = [], None
        for index, row in enumerate(rows):
            if start is None:
                start = row
            if index + 1 == len(rows) or rows[index + 1] != row + 1:
                spans.append(str(start) if start == row else f"{start}-{row}")
                start = None
        held = {mode: [s.id for s in steps if s.hold == mode] for mode in ("shared", "private")}
        if held["shared"] or held["private"]:
            lines.append(f"# GPU hold (tools/heavy_lock.py run --weight 2 per job, F16.46): shared GPU lock {len(held['shared'])} step(s) "
                         f"{' '.join(held['shared']) or '-'}; private GPU lock file {len(held['private'])} step(s) {' '.join(held['private']) or '-'}")
        owners = {s.owner for s in steps if s.owner and self.manifest.owner_answers.get(s.owner) is None}
        manual = sum(1 for s in steps if s.kind == "manual")
        markers = list(self.manifest.markers)
        lines.append(f"planned: {len(steps)} steps in rows {','.join(spans)}; manual {manual}; owner-open {len(owners)}; "
                     f"markers {len(markers)} ({' '.join(markers)})")
        return lines

    # -- execution -------------------------------------------------------------------------------------------------------------------
    def append_steps(self, line):
        self.ctx.out.mkdir(parents=True, exist_ok=True)
        with open(self.ctx.out / "steps.txt", "a") as handle:
            handle.write(line + "\n")

    def held(self, mode, holder, argv):
        """argv inside the weight-2 GPU hold `mode` (gpu_hold), or argv itself for None (module docstring "GPU hold")."""
        if mode is None:
            return list(argv)
        outer = os.environ.get("F16_HEAVY_LOCK_WEIGHT")
        if outer == "2":
            if mode == "private":   # review 2 of WP EXCL, finding 5: a raw-flock tool takes the shared file itself; the outer holder holds it
                raise UsageError(f"the battery runs under a weight-2 heavy_lock holder, which holds the shared GPU lock file: the raw-flock tool of "
                                 f"{holder} (a `private` hold) would find it held and report busy; run this step without an outer holder")
            return list(argv)   # the battery itself runs under a weight-2 holder: both slots and the shared GPU file are already held
        if outer:
            raise UsageError(f"the battery runs under a weight-{outer} heavy_lock holder: the weight-2 GPU hold of {holder} would wait for its "
                             "own slot")
        return [*gpu_hold_words(self.ctx, holder, mode), *argv]

    @staticmethod
    def held_wait(mode, seconds):
        """The runner's budget of a held command: its own timeout plus the hold's bounded wait (finding 4: the wait is not the command's)."""
        if mode is None or seconds is None or os.environ.get("F16_HEAVY_LOCK_WEIGHT") == "2":
            return seconds
        return seconds + GPU_HOLD_WAIT_SECONDS

    def record(self, step, k, code, verdict, name=None):
        self.append_steps(f"{self.now()} row {step.row} step {step.id} r{k} exit {code} {verdict} {name or step.name}")

    def attempt_suffix(self, step):
        uses = "{CHECK}" in " ".join(step.argv) or step.args.get("uses_check")
        folder = self.check_for(step.row, True) if uses else None
        found = re.fullmatch(r"a(\d+)", folder.name) if folder is not None else None
        return f" a{found.group(1)}" if found else ""

    def install_handlers(self):
        def handler(signum, frame):
            pid = _CURRENT.get("pid")
            if pid:
                try:
                    KILLPG(pid, signal.SIGKILL)
                except OSError:
                    pass
            if self.current is not None:
                step, k = self.current
                self.append_steps(f"{self.now()} row {step.row} step {step.id} r{k} exit {130 if signum == signal.SIGINT else 143} FAIL interrupted")
            write_outputs(self.ctx, self.manifest)
            raise SystemExit(1)
        previous = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = SIGNAL(sig, handler)
        return previous

    def restore_handlers(self, previous):
        for sig, old in previous.items():
            if old is not None:
                SIGNAL(sig, old)

    def execute(self, plan, resume_from=None):
        self.planned = [item for item in plan if isinstance(item, Step)]
        self.ctx.out.mkdir(parents=True, exist_ok=True)
        if resume_from is not None:
            self.append_steps(f"{self.now()} resume from row {resume_from}")
        previous = self.install_handlers()
        code = EXIT_OK
        try:
            for item in self.planned:
                verdict = self.run_step(item)
                if verdict in ("FAIL", "BUSY"):
                    code = EXIT_FAILED
                    if verdict == "BUSY" or item.fatal:
                        break
        finally:
            self.current = None
            self.restore_handlers(previous)
            write_outputs(self.ctx, self.manifest)
        return code

    def run_step(self, step):
        out = self.ctx.out
        k = next_run(out, step.id)
        folder = step_folder(out, step.id, k)
        folder.mkdir(parents=True, exist_ok=False)
        log = step_log(out, step.id, k)
        log.parent.mkdir(parents=True, exist_ok=True)
        self.current = (step, k)
        self.note = ""
        if step.owner:
            with open(out / "owners.jsonl", "a") as handle:
                handle.write(json.dumps({"id": step.id, "owner": step.owner, "row": step.row}) + "\n")
        try:
            name = step.name + self.attempt_suffix(step)
        except UsageError:
            name = step.name
        if step.kind == "manual":
            log.write_text(f"manual step: {step.name}\n")
            self.current = None
            self.record(step, k, 0, "MANUAL", name)
            return "MANUAL"
        if step.min_free_gib is not None:  # A3: a step with min_free_gib is preceded by the `disk` check (below the bound: FAIL, fatal)
            free = self.disk_free(_nearest_existing(out)) / (1 << 30)
            if free < step.min_free_gib:
                log.write_text(f"disk: free {free:.1f} GiB below the {step.min_free_gib:.1f} GiB this step needs\n")
                self.current = None
                self.record(step, k, 1, "FAIL", f"{name} disk")
                step.fatal = True
                return "FAIL"
        try:
            if step.kind == "builtin":
                verdict, code = self.run_builtin(step, k, folder, log)
            elif step.kind == "gate-direct":
                verdict, code = self.run_gate_direct(step, k, folder, log)
            else:
                verdict, code = self.run_command(step, k, folder, log)
        except UsageError as error:
            log.write_text(f"{error}\n")
            verdict, code = "FAIL", 2
        self.current = None
        self.record(step, k, code, verdict, f"{name} {self.note}" if self.note else name)
        return verdict

    def finish_text(self, verdict, step):
        return "OPEN-OWNER" if verdict == "PASS" and step.owner and self.manifest.owner_answers.get(step.owner) is None else verdict

    def run_builtin(self, step, k, folder, log):
        function = BUILTINS.get(step.builtin)
        if function is None:
            raise UsageError(f"no builtin named {step.builtin!r}")
        try:
            ok, text = function(self, step, k, folder)
        except HoldBusy as busy:   # finding 4: a GPU job of the builtin could not get its hold: BUSY, never FAIL
            log.write_text(f"{busy}\n")
            print(str(busy))
            return "BUSY", HEAVY_BUSY_EXIT
        log.write_text(text if text.endswith("\n") else text + "\n")
        print(text.rstrip())
        return self.finish_text("PASS" if ok else "FAIL", step), 0 if ok else 1

    def run_command(self, step, k, folder, log):
        argv = self.expand(step, k, strict=True)
        context = self.ctx_for(step)
        env = {name: expand_text(value, context, step.id, k, True, self.check_for(step.row, True)) for name, value in step.env.items()}
        cwd = expand_text(step.cwd, context, step.id, k, True, self.check_for(step.row, True))
        problems = self.run_actions(step.pre, step, k, folder, "")
        if problems:
            log.write_text("\n".join(problems) + "\n")
            return "FAIL", 1
        code = self.runner(self.held(step.hold, step.id, argv), env, cwd, str(log), self.held_wait(step.hold, step.timeout))   # judged on the step's own argv
        text = log.read_text(errors="replace") if log.exists() else ""
        verdict = judge(step, argv, code, text, self.manifest.owner_answers)
        if step.args.get("type") == "patch-run" and step.args.get("expect") == "red":
            verdict = judge_red(step, argv, code, text, self.manifest.owner_answers)
        problems = self.run_post_actions(step, k, folder, text, verdict_ok=verdict in ("PASS", "OPEN-OWNER"))
        if problems:
            with open(log, "a") as handle:
                handle.write("\n" + "\n".join(problems) + "\n")
            if verdict in ("PASS", "OPEN-OWNER"):
                verdict = "FAIL"
        return verdict, code

    def run_gate_direct(self, step, k, folder, log):
        head = self.latest_head()
        brief = self.read_brief(step.args["ticket"], branch=head)
        gate = next((g for g in brief["gates"] if g["id"] == step.args["gate"]), None)
        if gate is None:
            raise UsageError(f"{step.id}: ticket {step.args['ticket']} has no gate {step.args['gate']}")
        timeout = gate.get("timeout", GATE_DEFAULT_TIMEOUT)
        cwd = str(self.ctx.root)
        code = self.runner(self.held(step.hold, step.id, list(gate["cmd"])), {}, cwd, str(log), self.held_wait(step.hold, timeout))
        text = log.read_text(errors="replace") if log.exists() else ""
        if hold_busy(step.hold, code, text):   # finding 4: the GPU stayed busy for the whole bound, the gate never ran
            return "BUSY", code
        control_log = step_log(self.ctx.out, step.id, k, ".control")
        control_code = self.runner(self.held(step.hold, f"{step.id}.control", list(gate["control"]["cmd"])), {}, cwd, str(control_log),
                                   self.held_wait(step.hold, timeout))
        control_text = control_log.read_text(errors="replace") if control_log.exists() else ""
        if hold_busy(step.hold, control_code, control_text):
            return "BUSY", control_code
        verdict, why = judge_gate(gate, code, text, control_code, control_text)
        if why:
            with open(log, "a") as handle:
                handle.write(f"\n{why}\n")
        self.note = "non-discriminating" if "non-discriminating" in why else ""
        return self.finish_text(verdict, step), code

    def run_actions(self, actions, step, k, folder, text):
        problems = []
        for item in actions:
            name, args = item[0], item[1]
            function = ACTIONS.get(name)
            if function is None:
                problems.append(f"no action named {name!r}")
                continue
            problems += function(self, step, k, folder, args, text)
        return problems

    def run_post_actions(self, step, k, folder, text, verdict_ok=True):
        """The post actions of a finished command; returns the list of problems (empty = every check passed)."""
        wanted = [a for a in step.post if verdict_ok or (len(a) > 2 and a[2])]
        return self.run_actions(wanted, step, k, folder, text)


# --- rows -------------------------------------------------------------------------------------------------------------------------------
def _deps_flags():
    cache = f16_user_presets.user_presets(f16_user_presets.DEFAULT_CACHE)
    variables = next(p for p in cache["configurePresets"] if p["name"] == "f16-deps")["cacheVariables"]
    return [f"-D{name}={value}" for name, value in variables.items()]


def _configure_argv(build_dir, build_type, extra=()):
    return ["cmake", "-S", "{ROOT}", "-B", build_dir, "-G", "Ninja", f"-DCMAKE_BUILD_TYPE={build_type}", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", *_deps_flags(), *extra]


@row_builder(0)
def row_0(battery):
    prep = [dataclasses.replace(step, fatal=not battery.options.allow_open_prep) for step in battery.manifest.prep]   # B4 0.3 (R14), only with prep entries
    return [builtin_step("0.1", "clean tree", "clean", fatal=True),
            builtin_step("0.2", "manifest", "manifest", fatal=True),
            *prep,
            builtin_step("0.4", "inputs", "inputs", fatal=True),
            builtin_step("0.6", "free disk", "disk", fatal=True),
            command_step("0.7", "battery status", ["python3", "-I", "{PHASE}/tools/battery_pause.py", "--status"],
                         cwd="{PHASE}")]   # row 0 runs before 1.1 creates {ROOT}: a {ROOT} cwd fails to spawn (FileNotFoundError)


@row_builder(1)
def row_1(battery):
    plan = []
    state = battery.root_state()
    if state is not None:
        plan.append(f"# 1.1 skipped: root exists at {state}")
    else:
        plan.append(command_step("1.1", "battery root worktree", ["git", "-C", "{PHASE}", "worktree", "add", "--detach", "{ROOT}", battery.head_sha()],
                                 cwd="{PHASE}", fatal=True))
    plan += [command_step("1.2", "user presets", ["python3", "-I", "{ROOT}/tools/f16_user_presets.py", "--worktree", "{ROOT}"], fatal=True),
             command_step("1.3", "configure f16-reference", ["cmake", "--preset", "f16-reference"], fatal=True),
             # battery attempt 4 (2026-12-04): gate B0-SL-1 (row 21) runs --debug-shader-log, whose metallib target is not part of ALL
             # (cmake/App.cmake:207-235): the root builds it with ALL
             command_step("1.4", "build the root", ["{HEAVY:build}", "cmake", "--build", "{ROOT}/build/f16-reference", "-j", "8",
                                                    "--target", "all", "phosphor_shader_log_shaders"], fatal=True,
                          disk_gib=DISK_BUILD_GIB),
             builtin_step("1.5", "input links", "links", fatal=True),
             builtin_step("1.6", "binary hashes", "hashes", fatal=True),
             builtin_step("1.7", "battery-self-test", "battery-self-test", fatal=True, args={"inputs": "{PHASE}/build", "image_diff": "{B}/image_diff"}),
             *battery.marker_build_items(),
             command_step("1.9", "configure Debug", _configure_argv("{DEBUG}", "Debug"), fatal=True),
             command_step("1.10", "build Debug", ["{HEAVY:debug}", "cmake", "--build", "{DEBUG}", "-j", "8"], fatal=True, disk_gib=DISK_BUILD_GIB),
             builtin_step("1.11", "debug binary hash", "hash-debug", fatal=True)]
    return plan


def _check_step(battery, inv, row, out_token, expect="green", binary="{BIN}"):
    argv = ["{M}", "tools/f16_check.py", "--run", "--expect", expect, "--binary", binary, "--out", out_token]
    if inv.family:
        argv += ["--family", inv.family]
    if inv.variant:
        argv += ["--variant", inv.variant]
    if inv.validate:
        argv += ["--validate"]
    if inv.signal:
        argv += ["--signal", inv.signal]
    if inv.timeout is not None:
        argv += ["--timeout", str(inv.timeout)]
    argv += [f"--extra={token}" for token in inv.extras]
    for key in inv.only:
        argv += ["--only", key]
    return argv


def _partition_steps(battery, row):
    invocations = battery.partition(row)
    check_partition(battery.registry, invocations)
    steps = []
    for inv in invocations:
        if not inv.only:
            steps.append(f"# {inv.step_id} skipped: no selected keys")
            continue
        if inv.api_only:
            argv = ["env", "MTL_DEBUG_LAYER=1", "MTL_DEBUG_LAYER_WARNING_MODE=nslog", *_check_step(battery, inv, row, "{STEP}")]
            post = [("api-validation", {"keys": list(inv.only)}, False)]
        elif inv.shader_rt:   # decision D1: the RT keys under API + shader validation, own folder
            argv = _check_step(battery, inv, row, "{STEP}")
            post = [("validation-count", {"keys": list(inv.only), "suffix": _validate_suffix(inv)}, True)]
        else:
            argv = _check_step(battery, inv, row, "{CHECK}")
            post = [("copy-file", {"src": "{CHECK}/results.json", "dst": "{STEP}/results.json"}, True)]
        steps.append(command_step(inv.step_id, f"f16_check {inv.step_id}", argv, timeout=TIMEOUT_ROW18, post=post))
    return steps


@row_builder(18)
def row_18(battery):
    plan = [builtin_step("18.pre0", "attempt folder", "attempt", fatal=True)]
    plan += battery.hook(18, "pre")
    plan += _partition_steps(battery, 18)
    determinism = ["{M}", "tools/f16_check.py", "--run", "--expect", "green", "--binary", "{BIN}", "--out", "{STEP}"]
    keys = ("oit-planes-4", "oit-backdrop", "particles-image-sparse", "dec-equal-unlit")
    for key in keys:
        determinism += ["--only", key]
    plan.append(command_step("18.R", "determinism re-capture", determinism, timeout=TIMEOUT_ROW18,
                             post=[("compare-keys", {"keys": list(keys), "pattern": "*.pfm", "right": "{CHECK}"}, False)], args={"uses_check": True}))
    plan.append(builtin_step("18.C", "completeness", "completeness", args={"uses_check": True}))
    return plan


@row_builder(19)
def row_19(battery):
    return _partition_steps(battery, 19)


@row_builder(22)
def row_22(battery):
    return _partition_steps(battery, 22)


@row_builder(24)
def row_24(battery):
    gates = [command_step(f"24.{n}", f"gate {gid}", ["python3", "-I", "{ROOT}/tools/f16_gates.py", "--ticket", ticket, "--only", gid, "--repo", "{ROOT}",
                                                        "--out", "{STEP}/gates"])
             for n, (ticket, gid) in enumerate((("01a", "01a-QUIET"), ("45", "45-SMOKE-A"), ("45", "45-SMOKE-B")), start=1)]
    costs = ["python3", "-I", "tools/f16_costs.py"]
    common = ["--out", "{O}/costs", "--binary", "{BIN}", "--binary-sha256", "{SHA}"]
    plan = [builtin_step("24.pre0", "quiet machine: no heavy_lock holder, no build", "quiet", fatal=True),
            command_step("24.pre1", "battery status", ["python3", "-I", "{PHASE}/tools/battery_pause.py", "--status"]), *gates,
            command_step("24.4", "costs row 1 known cost", [*costs, "run", "--only", "1", *common, "--base-binary", "build/f16-base/phosphor", "--known-cost", "386"]),
            command_step("24.5", "costs all rows", [*costs, "run", *common]),  # P3 fired: no pending row, exit 8 (INCOMPLETE) no longer expected
            command_step("24.6", "costs control a-arm-clean", [*costs, "run", "--control", "a-arm-clean", "--only", "4", *common], expect_exit=(6,)),
            command_step("24.7", "costs control no-difference", [*costs, "run", "--control", "no-difference", "--only", "4", *common], expect_exit=(6,)),
            command_step("24.8", "costs row 10 fat", [*costs, "run", "--only", "10", "--fat", "{ROOT}/build/archive-floor/shaders/phosphor-archive.metallib",
                                                      "--archive", "{B}/shaders/phosphor-archive.metallib", *common], owner="W10-R5"),
            command_step("24.9", "costs row 11", [*costs, "run", "--only", "11", *common]),
            command_step("24.10", "costs summary", [*costs, "summarize", "--out", "{O}/costs"])]
    return plan


# --- builtins of rows 0 and 1 (A5, A6) ------------------------------------------------------------------------------------------------------
@builtin("quiet")
def b_quiet(battery, step, k, folder):
    """24.pre0 (closure round): row 24 starts only after every build and GPU row (Battery.check_quiet, also run before the invocation)."""
    try:
        battery.check_quiet()
    except UsageError as error:
        return False, str(error)
    return True, "quiet: heavy_lock has no holder and no waiter; no ninja / cmake --build / clang / metal process"


@builtin("tree-delta")
def b_tree_delta(battery, step, k, folder):
    """0.8 (closure round): this invocation runs on the SAME binary after a binary-neutral delta: the root moved base -> head, every changed
    path is binary-neutral, and binary.sha256 still verifies (the identity criterion)."""
    a = step.args
    relevant = [p for p in a["paths"] if f16_patch_build.binary_relevant(p)]
    lines = [f"tree delta {a['base']} -> {a['head']}: {len(a['paths'])} path(s), binary-relevant: {len(relevant)}", *(f"  {p}" for p in a["paths"])]
    try:
        check_resume(battery.ctx.out)
        lines.append(f"binary identity: {read_sha(battery.ctx.out)} (every line of binary.sha256 verifies)")
    except UsageError as error:
        return False, "\n".join([*lines, str(error)])
    return not relevant, "\n".join(lines)


@builtin("clean")
def b_clean(battery, step, k, folder):
    code, tracked = battery.git("status", "--porcelain", "--untracked-files=no")
    _, everything = battery.git("status", "--porcelain")
    untracked = sum(1 for line in everything.splitlines() if line.startswith("??"))
    text = f"tracked changes in {battery.ctx.phase}: {len([l for l in tracked.splitlines() if l.strip()])}; untracked files (they never reach the battery root): {untracked}"
    return code == 0 and not tracked.strip(), text + (("\n" + tracked) if tracked.strip() else "")


@builtin("manifest")
def b_manifest(battery, step, k, folder):
    """0.2 (B4): the full check_manifest on the tree that holds the manifest folder (`<tree>/tools/f16_battery`); on the phase tree, every file the
    git status of the manifest and briefs folders lists is a problem too (an untracked file is read there but never reaches the root)."""
    ctx = battery.ctx
    if ctx.manifest_dir is None:
        return False, "no manifest folder"
    tree = ctx.manifest_dir.parent.parent
    problems, lines = check_manifest(tree, manifest_dir=ctx.manifest_dir, registry=battery.registry)
    extra = []
    if tree == ctx.phase:
        code, text = battery.git("status", "--porcelain", "--untracked-files=all", "--", "tools/f16_battery", ".scratch/f16/briefs")
        extra = [f"git status: {line}" for line in text.splitlines() if line.strip()]
        if code != 0:
            extra.append(f"git status failed in {ctx.phase}")
    return not problems and not extra, "\n".join([*lines, *extra])


@builtin("disk")
def b_disk(battery, step, k, folder):
    """A3 'Free disk': the sum of disk_gib over the planned steps must fit the free space of OUT's nearest existing parent."""
    planned = sum(s.disk_gib or 0 for s in battery.planned)
    free = battery.disk_free(_nearest_existing(battery.ctx.out)) / (1 << 30)
    missing = [s.id for s in battery.planned if s.disk_gib is None and (s.lock == "heavy2" or s.args.get("needs_disk"))]
    text = f"disk: planned {planned:.1f} GiB, free {free:.1f} GiB; steps without an allowance (n/a): {' '.join(missing) or 'none'}"
    return planned <= free, text


@builtin("attempt")
def b_attempt(battery, step, k, folder):
    n = next_attempt(battery.ctx.out)
    target = attempt_folder(battery.ctx.out, n)
    target.mkdir(parents=True, exist_ok=False)
    battery.current_attempt = n
    return True, f"attempt folder {target}"


@builtin("links")
def b_links(battery, step, k, folder):
    ctx = battery.ctx
    problems = []
    wanted = [(ctx.root / "build" / "release", "f16-reference", ctx.root / "build" / "f16-reference")]
    wanted += [(ctx.root / "build" / name, str(ctx.phase / "build" / name), ctx.phase / "build" / name) for name in INPUT_LINKS]
    sponza = pathlib.Path(battery.main_checkout()) / SPONZA_DIR
    wanted.append((ctx.root / SPONZA_DIR, str(sponza), sponza))  # battery attempt 4: see SPONZA_DIR
    for link, target, must_exist in wanted:
        if not must_exist.exists():
            problems.append(f"{must_exist} does not exist")
        elif link.is_symlink():
            if os.readlink(link) != target:
                problems.append(f"{link} is a link to {os.readlink(link)}, expected {target}")
        elif link.exists():
            problems.append(f"{link} is in the way (the battery never deletes)")
        else:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
    return not problems, "\n".join(problems) if problems else f"{len(wanted)} links in place under {ctx.root}"


@builtin("hashes")
def b_hashes(battery, step, k, folder):
    paths = [battery.ctx.b / "phosphor", battery.ctx.b / "shaders" / "phosphor.metallib", battery.ctx.b / "shaders" / "phosphor-archive.metallib"]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        return False, "missing: " + " ".join(missing)
    target = write_binary_sha256(battery.ctx.out, paths)
    return True, target.read_text()


@builtin("hash-debug")
def b_hash_debug(battery, step, k, folder):
    debug = battery.ctx.debug / "phosphor"
    if not debug.is_file():
        return False, f"missing {debug}"
    target = battery.ctx.out / "binary.sha256"
    line = f"{hashlib.sha256(debug.read_bytes()).hexdigest()}  {os.path.realpath(debug)}"
    lines = target.read_text().splitlines() if target.is_file() else []
    if line not in lines:
        with open(target, "a") as handle:
            handle.write(line + "\n")
    return True, line


# --- builtins of the manifest layer (brief 46a2 B4) ---------------------------------------------------------------------------------------
def _prep_met(battery, check, tree):
    """(met, detail) of one 0.3 check: an allowlist line, a process-set entry, or script functions (B4).  The process set is the one the watch loads
    (tools/gpu_process_watch.py:40 load_set, :53-80 match_process(comm, args, gset))."""
    if "allowlist" in check:
        path = tree / "tools" / "testdata" / "metal_log_allowlist.txt"
        met = check["allowlist"] in (path.read_text(errors="replace").splitlines() if path.is_file() else [])
        return met, f"allowlist line {check['allowlist']!r} is {'in' if met else 'not in'} {path}"
    if "process_set" in check:
        argv = check["process_set"]
        gset = battery.watch_set if battery.watch_set is not None else gpu_process_watch.load_set()
        match = gpu_process_watch.match_process((argv.split() or [""])[0], argv, gset)
        return match is not None, f"process set: {argv!r} " + (f"matches {match}" if match else "matches no entry of the GPU process watch set")
    path = tree / "shaders" / "pipelines.mtl4-json"
    text = path.read_text(errors="replace") if path.is_file() else ""
    missing = [name for name in check["script_functions"] if name not in text]
    return not missing, f"script functions in {path}: " + (f"missing {', '.join(missing)}" if missing else "all present")


@builtin("prep")
def b_prep(battery, step, k, folder):
    """0.3.<file id>: met -> PASS (OPEN-OWNER while its owner is open); unmet with an open owner -> ok with `unmet;` (printed OPEN-OWNER); unmet
    otherwise -> FAIL (fatal, unless --allow-open-prep: then not fatal and `OPEN (--allow-open-prep):`)."""
    met, detail = _prep_met(battery, step.args["check"], battery.ctx.manifest_dir.parent.parent)
    if met:
        return True, f"met: {detail}"
    if step.owner and battery.manifest.owner_answers.get(step.owner) is None:
        return True, f"unmet; {detail} (owner item {step.owner} is open)"
    return False, ("OPEN (--allow-open-prep): " if battery.options.allow_open_prep else "") + f"unmet: {detail}"


@builtin("markers")
def b_markers(battery, step, k, folder):
    """0.5: every marker a planned step uses resolves, in the phase repository, to its recorded commit (`git rev-parse` of the source)."""
    problems, lines = [], []
    for name in step.args["names"]:
        spec = battery.manifest.marker_specs[name]
        kind, _, value = spec["source"].partition(" ")
        ref = value + "^1" if kind == "first-parent" else value
        code, text = battery.git("rev-parse", ref)
        if code != 0 or text.strip() != spec["commit"]:
            problems.append(f"marker {name}: {spec['source']} resolves to {text.strip() or 'nothing'}, expected {spec['commit']}")
        else:
            lines.append(f"marker {name}: {spec['source']} = {spec['commit']}")
    return not problems, "\n".join([*problems, *lines])


@builtin("patch-tree")
def b_patch_tree(battery, step, k, folder):
    """<id>.build of a patch-run: the verified patch tree from the cache (prebuild), else built now in slot s0 (incremental Release build).
    A patch that does not apply or a failed build is a FAIL of this step: the run step is never reached, so it is never a red."""
    a, log = step.args, []
    patch = battery.patch_file(a["patch"])
    try:
        tree, how = battery.patch_cache().ensure(a["commit"], patch, a["patch_sha256"], 0, log=log)
    except (RuntimeError, OSError) as error:
        return False, "\n".join([*log, f"patch tree refused: {error}"])
    record = f16_patch_build.PatchCache.record(tree)
    lines = [how, f"tree {tree / 'root'} at {a['commit']}", *(f"patched: {line}" for line in record.get("status", []))]
    lines += [f"{sha}  {name}" for name, sha in record["binaries"].items()]
    return True, "\n".join([*lines, *log])


@builtin("marker-links")
def b_marker_links(battery, step, k, folder):
    root = battery.ctx_for(step).marker_root()
    link, built = root / "build" / "release", root / "build" / "f16-reference"
    if not built.exists():
        return False, f"{built} does not exist"
    if link.is_symlink():
        if os.readlink(link) != "f16-reference":
            return False, f"{link} is a link to {os.readlink(link)}, expected f16-reference"
    elif link.exists():
        return False, f"{link} is in the way (the battery never deletes)"
    else:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to("f16-reference")
    sponza, assets = pathlib.Path(battery.main_checkout()) / SPONZA_DIR, root / SPONZA_DIR  # battery attempt 4: see SPONZA_DIR
    if not sponza.exists():
        return False, f"{sponza} does not exist"
    if assets.is_symlink():
        if os.readlink(assets) != str(sponza):
            return False, f"{assets} is a link to {os.readlink(assets)}, expected {sponza}"
    elif assets.exists():
        return False, f"{assets} is in the way (the battery never deletes)"
    else:
        assets.parent.mkdir(parents=True, exist_ok=True)
        assets.symlink_to(sponza)
    return True, f"{link} -> f16-reference; {assets} -> {sponza}"


@builtin("marker-hashes")
def b_marker_hashes(battery, step, k, folder):
    ctx = battery.ctx_for(step)
    release = ctx.marker_root() / "build" / "release"
    paths = [release / "phosphor", release / "shaders" / "phosphor.metallib", release / "shaders" / "phosphor-archive.metallib"]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        return False, "missing: " + " ".join(missing)
    return True, write_binary_sha256(ctx.out / "markers" / step.marker, paths).read_text()


@builtin("marker-hash-debug")
def b_marker_hash_debug(battery, step, k, folder):
    ctx = battery.ctx_for(step)
    debug = ctx.marker_root() / "build" / "debug" / "phosphor"
    if not debug.is_file():
        return False, f"missing {debug}"
    target = ctx.out / "markers" / step.marker / "binary.sha256"
    line = f"{hashlib.sha256(debug.read_bytes()).hexdigest()}  {os.path.realpath(debug)}"
    if line not in (target.read_text().splitlines() if target.is_file() else []):
        with open(target, "a") as handle:
            handle.write(line + "\n")
    return True, line


def _out_folder(battery, step, out):
    """The folder an `out` of a manifest check names: the attempt of row 18, or the newest PASS run of a (marker) step."""
    if out["kind"] == "row18":
        folder = battery.check_for(step.row, True)
        if folder is None:
            raise UsageError("out row18: no attempt folder (rows 19-23 refuse without a completeness line in steps.txt)")
        return folder
    folder = newest_pass_run(battery.ctx.out, out["id"])
    if folder is None:
        raise UsageError(f"no PASS run of {out['id']}")
    return folder


@builtin("compare-files")
def b_compare_files(battery, step, k, folder):
    sides = []
    for name in ("left", "right"):
        side = step.args[name]
        base = f16_check.key_dir(_out_folder(battery, step, side["out"]), side["key"], side["suffix"])
        sides.append([base / rel for rel in side["files"]])
    return _verdict(compare_files(zip(*sides)), f"compare-files: {len(sides[0])} pair(s) byte-identical")


@builtin("log-check")
def b_log_check(battery, step, k, folder):
    args, problems = step.args, []
    for key in args["keys"]:
        log = f16_check.key_dir(_out_folder(battery, step, args["out"]), key, args["suffix"]) / "engine.log"
        if not log.is_file():
            problems.append(f"{log} is missing")
            continue
        text = log.read_text(errors="replace")
        problems += [f"{key}: required pattern {p!r} not found in {log}" for p in args["require"] if not re.search(p, text, re.M)]
        problems += [f"{key}: forbidden pattern {p!r} found in {log}" for p in args["forbid"] if re.search(p, text, re.M)]
    return not problems, "\n".join(problems) if problems else f"log-check: {len(args['keys'])} log(s) as required"


def _json_equal(a, b):
    """JSON equality: a bool is never a number, containers compare element-wise."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if _is_number(a) and _is_number(b):
        return a == b
    return type(a) is type(b) and a == b


def _dotted(report, path):
    node = report
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False, None
    return True, node


@builtin("report-check")
def b_report_check(battery, step, k, folder):
    args, problems = step.args, []
    for key in args["keys"]:
        path = f16_check.key_dir(_out_folder(battery, step, args["out"]), key, args["suffix"]) / "report.json"
        report = _json(path)
        if report is None:
            problems.append(f"{path} is missing or unreadable")
            continue
        for dotted, wanted in args["fields"].items():
            found, value = _dotted(report, dotted)
            if not found or not _json_equal(value, wanted):
                problems.append(f"{key}: {dotted} is {value!r} ({'absent' if not found else 'present'}), expected {wanted!r}")
    return not problems, "\n".join(problems) if problems else f"report-check: {len(args['keys'])} report(s) as required"


@builtin("link-clip")
def b_link_clip(battery, step, k, folder):
    """R5: link the PASSed clip folder of the previous attempt into this one (an existing path refuses; nothing is re-captured or deleted)."""
    check = battery.check_for(step.row, True)
    if check is None:
        raise UsageError("link-clip: no attempt folder")
    source = battery.ctx.out / "f16-check" / f"a{step.args['prev']}" / step.args["subdir"]
    target = check / step.args["subdir"]
    if not source.exists():
        return False, f"{source} does not exist"
    if target.exists() or target.is_symlink():
        return False, f"{target} exists: the battery never overwrites"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source)
    return True, f"linked {target} -> {source}"


# --- rows 2-17, 20, 21, 23, 25, 26 (A6) --------------------------------------------------------------------------------------------------
_VISUAL_PASS = r"^visual check: all benches pass$"
_COPY_VISUAL = [("copytree", {"src": "{B}/visual-check", "dst": "{STEP}/visual-check"}, False)]
_LOCKED = ["{LOCK}"]


@row_builder(2)
def row_2(battery):
    return [command_step("2.1", "ctest", ["ctest", "--test-dir", "{B}", "--output-on-failure", "-j", "4"]),
            builtin_step("2.2", "ctest registration", "registration")]


@row_builder(3)
def row_3(battery):
    return [command_step("3.1", "Metal host syntax (macOS emulation)", ["zsh", "tools/syntax_check_macos.sh", "{B}"],
                         expect_regex=r"^syntax check: [0-9]+ files, 1 failed \(1 known\), [0-9]+ warnings$")]  # tools/syntax_check_macos.sh:6-12


@row_builder(4)
def row_4(battery):
    flags = ("", "--debug-async-compute", "--debug-graph-transients", "--debug-split-encoding")
    return [command_step(f"4.{n}", f"visual_check {flag or 'default'}", [*_LOCKED, "env", "BENCH8_ARGS=--instances 100000", f"EXTRA_ARGS={flag}", "bash",
                                                                      "tools/visual_check.sh", "{B}", "build/reference-f16-base"],
                         expect_regex=_VISUAL_PASS, post=list(_COPY_VISUAL)) for n, flag in enumerate(flags, start=1)]


@row_builder(5)
def row_5(battery):
    # --scene procedural: the battery root links assets/sponza (1.5, for f7_f8_check and 14a), and on Sponza bench 4's debug modes 1 / 2 the generic and
    # specialised forward pipelines differ (48 081 / 69 903 px, the open defect of docs/research/2026-10-04-post-f8-review.md, prerequisite of OPT-2.0;
    # attempt 5's 5.1 reproduced it bit for bit).  The F15 record (284 compatible, worst 26 px) and attempts 2-3 ran bench 4's procedural fallback.
    return [command_step("5.1", "variant_check indexed", [*_LOCKED, "env", "EXTRA_ARGS=--scene procedural", "bash", "tools/variant_check.sh", "{B}"],
                         expect_regex=r"^variant check: all pass$"),
            command_step("5.2", "variant_check mesh", [*_LOCKED, "env", "EXTRA_ARGS=--geometry-path mesh --meshlet-cull off --scene procedural", "bash",
                                                       "tools/variant_check.sh", "{B}"],
                         expect_regex=r"^variant check: all pass$")]


def _xpc(sid, count, **kw):
    return command_step(sid, f"XPC retry fixture N={count}", [*_LOCKED, "{BIN}", "--scene", "procedural", "--bench", "1", "--frames", "8", "--warmup", "0",
                                                              "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--no-pipeline-archive",
                                                              "--debug-pipeline-xpc-fail", str(count)], **kw)


@row_builder(6)
def row_6(battery):
    jit = f16_check.replace_options(f15_check.capture_command("{BIN}", "specular-grid-sun", pathlib.PurePosixPath("{STEP}")),
                                    ["--rt", "on", "--reflections", "rt", "--no-pipeline-archive", "--harvest-pipelines", "{STEP}/harvest.mtl4-json"])
    activation = ["bash", "tools/f16_activation_check.sh", "{B}", "600"]
    return [command_step("6.1", "archive_check", [*_LOCKED, "bash", "tools/archive_check.sh", "{B}", "build/reference-f16-base"],
                         expect_regex=r"^archive check: all scenarios pass$", owner="W10-R5"),
            command_step("6.2", "hitch_check", [*_LOCKED, "bash", "tools/hitch_check.sh", "{B}"], expect_regex=r"^OK: no hitches"),
            command_step("6.3", "runtime JIT of reflection_rt_lobe", [*_LOCKED, "env", "MTL_DEBUG_LAYER=1", "MTL_DEBUG_LAYER_WARNING_MODE=nslog", *jit],
                         expect_regex=[r"\| failures 0 \|", r"Pipeline descriptors written to"],
                         post=[("file-contains", {"path": "{STEP}/harvest.mtl4-json", "text": "reflection_rt_lobe"}, False)]),
            _xpc("6.4", 2, expect_regex=[r"\| failures 0 \|", r"\| compile retries 2$"]),
            _xpc("6.5", 4, expect_exit=(1,), expect_regex=r"failed"),
            command_step("6.6", "activation-toggle", [*_LOCKED, *activation, "--scene", "procedural", "--bench", "2", "--render-path", "visibility",
                                                      "--geometry-path", "mesh", "--resolution", "1920x1080", "--fixed-timestep", "--lighting-seed", "1",
                                                      "--material-scenario", "activation-toggle", "--material-toggle-every", "20"], expect_regex=r"hitches 0"),
            command_step("6.7", "particle emitter activation rig", [*_LOCKED, *activation, "--scene", "procedural", "--bench", "2", "--material-scenario",
                                                                   "particles-image-sparse/late=1", "--render-path", "visibility", "--geometry-path", "mesh",
                                                                   "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
                                                                   "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution",
                                                                   "1280x720", "--fixed-timestep", "--no-gpu-timing", "--transparency", "on",
                                                                   "--particle-capacity", "4096", "--particle-sort", "on",
                                                                   # battery triage 2026-12-02: the late emitters appear at frame 60
                                                                   # (ParticleValidation::ImageLateFrame) and the switch is recorded only
                                                                   # while measuring; the script's --warmup 120 hid it (the app keeps the
                                                                   # last --warmup)
                                                                   "--warmup", "30"], expect_regex=r"hitches 0")]


@row_builder(7)
def row_7(battery):
    return [command_step("7.1", "exactness", [*_LOCKED, "zsh", "tools/f16_exact.sh", "{B}", "{STEP}"]),
            builtin_step("7.2", "exactness vs 01b", "compare-exact", args={"left": "{STEP of 7.1}", "right": "{ROOT}/build/f16-baseline/exact"})]


@row_builder(8)
def row_8(battery):
    return [command_step("8.1", "f15_check", ["env", f"TERRAIN_MATERIALS_DIR={TERRAIN_MATERIALS_DIR}", "{M}", "tools/f15_check.py", "--run", "--expect", "green",
                                              "--binary", "{BIN}", "--out", "{STEP}/f15-check", "--reference-cache", "build/f16-baseline/f15-check"],
                         expect_exit=(1,), expect_regex=r"^RED \(exit 1\)$", timeout=TIMEOUT_8_1, disk_gib=DISK_F15_CHECK_GIB),  # tools/f15_check.py:2656
            builtin_step("8.2", "f15 states vs 01b", "f15-states")]


@row_builder(9)
def row_9(battery):
    return [command_step("9.1", "F13/F14 corpus", ["zsh", "tools/f16_corpus_freeze.sh", "{BIN}", "{STEP}/f13-f14"], timeout=TIMEOUT_9_1, disk_gib=DISK_CORPUS_GIB),
            builtin_step("9.2", "F13/F14 states vs 01b", "f13-states")]


@row_builder(10)
def row_10(battery):
    base = [*_LOCKED, "{BIN}", "--scene", "procedural", "--bench", "8", "--instances", "100000", "--frames", "32", "--warmup", "0", "--fixed-timestep", "--no-ui",
            "--no-vsync", "--offscreen", "--pipeline-sync"]
    meshlets = [*_LOCKED, "{BIN}", "--scene", "procedural", "--bench", "7", "--geometry-path", "mesh", "--culling-script", "--frames", "32", "--warmup", "0",
                "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync"]
    plan = [command_step("10.1", "GPU-scene self-check", [*base, "--debug-gpu-scene", "8"], expect_regex=r"^GPU-SCENE .*PASS", reject_regex=r"FAIL")]
    for n, corrupt in enumerate(("delta", "plane", "command", "touch"), start=2):
        plan.append(command_step(f"10.{n}", f"GPU-scene corruption {corrupt}", [*base, "--debug-gpu-scene", "8", "--debug-gpu-scene-corrupt", corrupt],
                                 expect_exit=(1,), expect_regex=r"FAIL"))
    plan.append(command_step("10.6", "meshlet self-check", [*meshlets, "--debug-meshlets", "8"], expect_regex=r"^MESHLETS .*PASS", reject_regex=r"FAIL"))
    for n, corrupt in enumerate(("id", "depth", "count"), start=7):
        plan.append(command_step(f"10.{n}", f"meshlet corruption {corrupt}", [*meshlets, "--debug-meshlets", "8", "--debug-meshlets-corrupt", corrupt],
                                 expect_exit=(1,), expect_regex=r"\| FAIL \|"))
    # Battery triage 2026-12-02 (attempt 2): the main checkout's build/reference-f6base / -f6mesh date from 2026-10-04 (F6), so every
    # visual and forced-overflow line of f6_check differed by millions of pixels against them (R13 recorded only the visual_check lines).
    # f6_check's references are the indexed path and the mesh path with culling off OF THE SAME BUILD (tools/f6_check.sh:8-11): the step
    # takes them from {DEBUG} with visual_check --update (API + shader validation as usual), then every line of f6_check is judged.
    refs = ("set -e; R={STEP}/f6-refs; mkdir -p $R/base $R/mesh; "
            "EXTRA_ARGS= bash tools/visual_check.sh {DEBUG} $R/base --update > $R/base.log 2>&1; "
            "EXTRA_ARGS='--geometry-path mesh --meshlet-cull off' bash tools/visual_check.sh {DEBUG} $R/mesh --update > $R/mesh.log 2>&1; "
            "F6_REFERENCE_BASE=$R/base F6_REFERENCE_MESH=$R/mesh zsh tools/f6_check.sh {DEBUG} {B} --quick")
    plan.append(command_step("10.10", "f6_check --quick", [*_LOCKED, "zsh", "-c", refs], declared_lock="gpu_lock",
                             expect_exit=(0,), expect_regex=r"^f6 check: all pass", post=[("f6-lines", {}, True)]))  # R13, triage 2026-12-02
    return plan


@row_builder(11)
def row_11(battery):
    return [command_step("11.1", "forced Apple9, six F15 scenarios", ["zsh", "tools/f16_apple9.sh", "{BIN}", "{STEP}"],
                         post=[("apple9", {"baseline": "{ROOT}/build/f16-baseline/apple9-f15"}, False)]),
            command_step("11.2", "forced Apple9 exactness", [*_LOCKED, "env", "EXTRA=--force-family apple9 --pipeline-sync", "zsh", "tools/f16_exact.sh", "{B}", "{STEP}"],
                         post=[("compare-exact", {"left": "{STEP}", "right": "{ROOT}/build/f16-baseline/exact-apple9"}, False)]),
            command_step("11.3", "forced Apple9 visual_check", [*_LOCKED, "env", "BENCH8_ARGS=--instances 100000", "EXTRA_ARGS=--force-family apple9 --pipeline-sync", "bash",
                                                              "tools/visual_check.sh", "{B}", "build/reference-f16-base-apple9"],
                         expect_regex=_VISUAL_PASS, post=list(_COPY_VISUAL))]


@row_builder(12)
def row_12(battery):
    plan = [command_step(f"12.{n}", f"f15_transport_check {case}", ["{U}", "tools/f15_transport_check.py", case, "--binary", "{BIN}", "--out", f"{{STEP}}/{case}"])
            for n, case in enumerate(("masked", "volume", "thin-backlit", "glass-weights", "csm-thin"), start=1)]
    plan.append(command_step("12.6", "f15_glass_receiver_check", ["{U}", "tools/f15_glass_receiver_check.py", "--run", "--binary", "{BIN}", "--out", "{STEP}"]))
    for n, tool in ((7, "f15_texture_transform_check"), (8, "f15_texture_transform_secondary"), (9, "f15_texture_transform_layers")):
        plan.append(command_step(f"12.{n}", tool, [*_LOCKED, "{U}", f"tools/{tool}.py", "--run", "--binary", "{BIN}", "--out", "{STEP}"]))
    plan += [command_step("12.10", "f15_vertex_color_check", [*_LOCKED, "{U}", "tools/f15_vertex_color_check.py", "run", "{STEP}", "{BIN}"]),
             command_step("12.11", "f15_vertex_color_secondary", [*_LOCKED, "{U}", "tools/f15_vertex_color_secondary.py", "--run", "--binary", "{BIN}", "--out", "{STEP}"]),
             command_step("12.12", "f15_gi_glass_shadow_check", [*_LOCKED, "{U}", "tools/f15_gi_glass_shadow_check.py", "--run", "--binary", "{BIN}", "--out", "{STEP}"]),
             command_step("12.13", "f15_unlit_gi_check", [*_LOCKED, "{U}", "tools/f15_unlit_gi_check.py", "run", "{STEP}", "{BIN}"]),
             command_step("12.14", "f15_unlit_lights_check", [*_LOCKED, "{U}", "tools/f15_unlit_lights_check.py", "run", "{STEP}", "{BIN}"]),
             command_step("12.15", "f15_residue_check", ["{U}", "tools/f15_residue_check.py", "--binary", "{BIN}", "--case", "all", "--out", "{STEP}"]),
             command_step("12.16", "f15_shadowed_hit_check off", ["{U}", "tools/f15_shadowed_hit_check.py", "--binary", "{BIN}", "--mode", "off", "--out", "{STEP}"]),
             command_step("12.17", "f15_shadowed_hit_check ddgi", ["{U}", "tools/f15_shadowed_hit_check.py", "--binary", "{BIN}", "--mode", "ddgi", "--out", "{STEP}"]),
             command_step("12.18", "f15_gi_environment_check", ["{U}", "tools/f15_gi_environment_check.py", "--binary", "{BIN}", "--out", "{STEP}"]),
             command_step("12.19", "f15_walk_clip_check", ["{U}", "tools/f15_walk_clip_check.py", "--run", "--binary", "{BIN}", "--out", "{STEP}"]),
             command_step("12.20", "f15_aniso_lobe_check", [*_LOCKED, "{U}", "tools/f15_aniso_lobe_check.py", "--run", "--binary", "{BIN}", "--out", "{STEP}"])]
    return plan


@row_builder(13)
def row_13(battery):
    chess = ["{U}", "tools/f15_chess_check.py"]
    # Battery triage 2026-12-03 (attempt 2): 13.2 timed out at 7200 s inside the Mitsuba subsurface reference, rendered at the tool's
    # default 8 classes / 2048 spp that F15's recorded result never used (F15 ticket 20: 6 classes, 512 spp; the default is now that).
    # The battery's chess snapshots have F15's digests (white 641068ed..., black 5304ceeb...), so 13.2 reuses F15's battery-r5 reference
    # (copied to <main>/build/f16-chess-reference) through --reference-from, which checks snapshot digest, script sha256 and settings
    # (tools/f15_chess_check.py reuse_reference); any mismatch renders, with a persistent content-keyed cache and a 6 h timeout.
    main = battery.main_checkout()
    cache = f"F15_REFERENCE_CACHE={main}/build/f16-chess-reference-cache"
    return [command_step("13.1", "chess rigs GREEN", [*chess, "--run", "--expect", "green", "--group", "backlight", "--group", "sidelight", "--group", "shadow",
                                                      "--binary", "{BIN}", "--out", "{STEP}"]),
            command_step("13.2", "chess king / queen bound RED as declared",
                         ["env", cache, *chess, "--run", "--expect", "red", "--group", "sssbound", "--binary", "{BIN}", "--out", "{STEP}",
                          "--reference-from", f"{main}/build/f16-chess-reference"],
                         timeout=21600, expect_regex=r"^RED \(exit 0\); details in "),  # tools/f15_chess_check.py:600-608, :722 (R14)
            command_step("13.3", "chess O7", [*chess, "--o7", "--binary", "{BIN}", "--out", "{STEP}"]),
            command_step("13.4", "chess validation", [*_LOCKED, "{U}", "tools/f15_chess_validate.py", "run", "{STEP}", "{BIN}"])]


@row_builder(14)
def row_14(battery):
    return [command_step("14.1", "spot falloff DI paths", [*_LOCKED, "{U}", "tools/f15_spot_falloff_check.py", "run", "{STEP}", "{BIN}"]),
            command_step("14.2", "spot falloff secondary arms RED as declared", [*_LOCKED, "{U}", "tools/f15_spot_falloff_check.py", "arms-run", "{STEP}", "{BIN}"],
                         expect_exit=(1,), expect_regex=r"^FAIL$")]  # tools/f15_spot_falloff_check.py:344, :498; docs/F15_HANDOFF.md:226-228 (R14)


@row_builder(15)
def row_15(battery):
    # Battery triage 2026-12-03 (attempt 2): the chess and corpus cases need KHRONOS_CORPUS_DIR (tools/f15_permutations.py:79, :120-122);
    # the corpus is the root's build/khronos-corpus, the folder 17.pre1 already reads.
    return [command_step("15.1", "F15.2 permutation equivalence",
                         ["env", "KHRONOS_CORPUS_DIR={ROOT}/build/khronos-corpus", "{U}", "tools/f15_permutations.py", "equivalence", "--out", "{STEP}",
                          "--binary", "{BIN}"],
                         expect_regex=r'^\{"cases": 238, "scenes": 168, "failures": \[\], "cls_bitwise_zero_cases": 238, "cls_max_ulp": 0,')]  # f15_permutations.py:316, :334-336


@row_builder(16)
def row_16(battery):
    plan = []
    for n, script in enumerate(("f13_overflow_emission_check.sh", "f15_lobe_guide_overflow_check.sh", "f15_subsurface_overflow_check.sh",
                                "f15_transport_overflow_check.sh"), start=1):
        interpreter = shebang_interpreter(battery.ctx.phase / "tools" / script)
        plan.append(command_step(f"16.{n}", script, [*_LOCKED, interpreter, f"tools/{script}", "{BIN}", "{STEP}"]))
    plan.append(command_step("16.5", "gate 44c-FIXTURE", ["python3", "-I", "{ROOT}/tools/f16_gates.py", "--ticket", "44c", "--only", "44c-FIXTURE", "--repo", "{ROOT}",
                                                           "--out", "{STEP}/gates"]))
    plan.append(builtin_step("16.6", "row-16 coverage by row-18 keys", "covered",
                             args={"gates": ["OVF-1", "DEC-6", "DEC-7"], "keys": ["dec-overflow", "dec-overflow-textured", "dec-overflow-normal", "dec-emission-overflow",
                                                                                   *DEFAULT_DERIVED_RIG_KEYS]}))
    return plan


def _transmission_capture(sid, name):
    gltf = "{ROOT}/build/khronos-corpus/TransmissionTest/glTF/TransmissionTest.gltf"
    return command_step(sid, name, [*_LOCKED, "{BIN}", "--bench", "4", "--scene", gltf, "--corpus-rig", "0,0", "--render-path", "visibility", "--geometry-path", "mesh",
                                    "--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "probes", "--ao", "off",
                                    "--lighting-denoise", "off", "--post", "--tonemap", "aces", "--upscaler", "native", "--resolution", "1024x768", "--warmup", "48",
                                    "--frames", "48", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--capture",
                                    "{STEP}/engine.png", "--report", "{STEP}/report.json"])


@row_builder(17)
def row_17(battery):
    second = _transmission_capture("17.pre2", "TransmissionTest RT-off, second capture")
    second.post = [("compare-pair", {"a": "{STEP of 17.pre1}/engine.png", "b": "{STEP}/engine.png"}, False),
                   ("copy-defects", {"folder": "{STEP}", "dst": "{ROOT}/build/f16-defects/transmissiontest-rtoff"}, False)]
    # closure a7 (WP G43, merged by tools/f16_closure_merge.py): a gate that 43.json's gates map marks `superseded` is not run here;
    # its replacement steps (46c) run in this row's post hook.  The pause before gate n stays only when an earlier gate remains.
    superseded = {gid for stem, gid, cls, _ in battery.manifest.coverage if stem == "43" and cls == "superseded"}
    steps = [_transmission_capture("17.pre1", "TransmissionTest RT-off, first capture"), second]
    active = [(n, gid) for n, gid in enumerate(("43-RUN", "43-APPLE9", "43-VALIDATE"), start=1) if gid not in superseded]
    for index, (n, gid) in enumerate(active):
        if index:
            steps.append(pause_step(f"17.pause{n - 1}"))
        steps.append(Step(id=f"17.{n}", row=17, name=f"gate {gid}", kind="gate-direct", args={"ticket": "43", "gate": gid}, owner="G1" if gid == "43-RUN" else None))
    return steps


@row_builder(20)
def row_20(battery):
    # Battery attempt 4 (2026-12-04): the control group ran first and, after its seeds, stopped in write_control, which takes the PFM
    # header of the clips from transmission-rt8 (tools/f15_clip_check.py:293), a transmission capture.  F15's order (ticket 13): the
    # transmission captures (judged "no converged control", exit 5), the control seeds into the same out, then the transmission
    # evaluation against the converged control (no GPU process).
    clip = ["{U}", "tools/f15_clip_check.py"]
    return [command_step("20.1", "f15 clip transmission captures", [*clip, "--run", "--group", "transmission", "--binary", "{BIN}", "--out", "{STEP}"],
                         expect_exit=(5,), expect_regex=r"^CONTROL NOT CONVERGED: NOT JUDGED \(exit 5\)$"),  # tools/f15_clip_check.py:641-646, :802-819
            command_step("20.2", "f15 clip control group", [*clip, "--run", "--group", "control", "--binary", "{BIN}", "--out", "{STEP of 20.1}"],
                         expect_regex=r"^control converged$"),
            command_step("20.3", "f15 clip transmission judged", [*clip, "--evaluate", "--group", "transmission", "--binary", "{BIN}", "--out", "{STEP of 20.1}"],
                         expect_regex=r"^ALL EXPECTATIONS MET \(exit 0\)$")]


@row_builder(21)
def row_21(battery):
    return [builtin_step("21.1", "no 124-byte in shaders and src", "no-124"),
            Step(id="21.2", row=21, name="gate 44A-FIXTURE", kind="gate-direct", args={"ticket": "44a", "gate": "44A-FIXTURE"}),
            command_step("21.3", "f15_glass_receiver_check cache", ["{U}", "tools/f15_glass_receiver_check.py", "--run", "--only", "cache", "--binary", "{BIN}", "--out", "{STEP}"]),
            builtin_step("21.4", "row-21 coverage by row-18 keys", "covered",
                         args={"patterns": [r"^particles-pool", r"^decal-mask-64", r"^dec-(attach|order)", r"depth-copy|opaque-depth", r"^oit-partial-render", r"^guide-"]})]


@row_builder(23)
def row_23(battery):
    o7 = builtin_step("23.2", "O7 first-use window twins", "o7", args={"uses_check": True},
                      plan_text="o7: a first-use window twin (--warmup 0, allocation trace) per distinct recorded renderer command and per script key and forward (every f16_check output), for every non-zero report, chosen after row 18")
    o7.lock = "gpu_lock"
    o7.hold = "shared"   # F16.46: each twin (`{LOCK}`-wrapped) inside its own weight-2 GPU hold
    leaks = [*_LOCKED, "leaks", "--atExit", "--", *f16_check.capture_command("{BIN}", battery.registry.keys["oit-planes-4"], pathlib.PurePosixPath("{STEP}"))]
    # Battery attempt 4 (2026-12-04): 23.1 classes each non-zero report by 23.2's twins (o7_rerun(out) in b_allocations), so 23.2 runs
    # first; in id order 23.1 found no re-run and classed 571 reports O7-MISSING.
    return [o7, builtin_step("23.1", "allocations", "allocations", args={"uses_check": True}),
            command_step("23.3", "leaks of an OIT rig", leaks, expect_regex=r": 0 leaks for 0 total leaked bytes")]


@row_builder(25)
def row_25(battery):
    metrics = ["python3", "-I", "tools/f16_archive_metrics.py"]
    return [command_step("25.pre1", "configure the floor archive build", _configure_argv("{ROOT}/build/archive-floor", "Release", ["-DPHOSPHOR_ARCHIVE_ARCHS=floor"]), fatal=True),
            command_step("25.1", "archive metrics of the native archive", [*metrics, "--script", "shaders/pipelines.mtl4-json", "--archive", "{B}/shaders/phosphor-archive.metallib"],
                         expect_regex=r"^descriptors: total: \d+$", owner="W10-R5", post=[("descriptors-limit", {}, False)]),
            command_step("25.2", "build the floor archive", ["{HEAVY:floor}", "cmake", "--build", "{ROOT}/build/archive-floor", "--target", "phosphor_archive", "-j", "8"],
                         disk_gib=DISK_BUILD_GIB),
            command_step("25.3", "archive metrics of the floor archive", [*metrics, "--fat", "{ROOT}/build/archive-floor/shaders/phosphor-archive.metallib"],
                         expect_regex=r"^fat: within budget", owner="W10-R5")]


@row_builder(26)
def row_26(battery):
    abt = ["{HEAVY:abt}", "python3", "-I", "tools/archive_build_time.py", "--build-dir", "{B}", "--runs", "3"]
    return [command_step("26.1", "archive build time, final script", abt),
            command_step("26.2", "archive build time, 06750122 script", [*abt, "--script", "{STEP}/pipelines-06750122.mtl4-json"],
                         pre=[("write-git-show", {"rev": "06750122", "path": "shaders/pipelines.mtl4-json", "dst": "{STEP}/pipelines-06750122.mtl4-json"})],
                         post=[("growth", {}, False)])]


# --- builtins of rows 0-26 that compare, scan and count (A8) --------------------------------------------------------------------------------
def _load(path):
    return json.loads(pathlib.Path(path).read_text())


def _verdict(found, header):
    lines = [header, *[f"  {p}" for p in found.problems], *[f"  note: {n}" for n in found.notes]]
    return found.ok, "\n".join(lines)


@builtin("inputs")
def b_inputs(battery, step, k, folder):
    ctx = battery.ctx
    build = ctx.phase / "build"
    problems = [f"missing input {build / n}" for n in INPUT_LINKS if not (build / n).exists()]
    problems += [f"missing {build / ref / f'bench{n}.png'}" for ref in REFERENCE_FOLDERS for n in range(1, 9) if not (build / ref / f"bench{n}.png").is_file()]
    code, text = battery.query(["shasum", "-a", "256", "-c", "build/f16-baseline/MANIFEST.sha256"], str(ctx.phase), 600)
    if code != 0:
        problems.append("shasum -c build/f16-baseline/MANIFEST.sha256 failed: " + text.strip()[:400])
    main = pathlib.Path(battery.main_checkout())
    external = [main / "assets/sponza/Sponza.gltf", main / "build/f13-reference-clips-20261110", main / "build/reference-f6base", main / "build/reference-f6mesh",
                main / "build/quality-venv/bin/python", pathlib.Path(TERRAIN_MATERIALS_DIR),
                *[main / f"build/f15-reference-clips-ms/{s}/clip/clip_report.json" for s in CLIP_SCENARIOS]]
    problems += [f"missing external input {p}" for p in external if not p.exists()]
    code, text = battery.query([*UV_M, "-c", "import mitsuba, numpy"], str(ctx.phase), 600)
    if code != 0:
        problems.append("the uv probe (mitsuba, numpy) failed: " + text.strip()[:300])
    return not problems, "\n".join(problems) if problems else f"inputs ok: {len(INPUT_LINKS)} folders, {len(external)} external inputs, MANIFEST.sha256, uv probe"


@builtin("battery-self-test")
def b_self_test(battery, step, k, folder):
    inputs = battery.expand_arg(step.args["inputs"], step, k, folder)
    image_diff = battery.expand_arg(step.args["image_diff"], step, k, folder)
    lines, ok = battery_self_test(folder, inputs, image_diff, repo=battery.ctx.phase, query=battery.query)
    return ok, "\n".join(lines)


@builtin("registration")
def b_registration(battery, step, k, folder):
    code, text = battery.query(["ctest", "--test-dir", str(battery.ctx.b), "--show-only=json-v1"], str(battery.ctx.root), 300)
    if code != 0:
        return False, f"ctest --show-only=json-v1 failed: {text.strip()[:300]}"
    commands = battery.ctx.b / "compile_commands.json"
    return _verdict(registration(json.loads(text), _load(commands) if commands.is_file() else [], battery.ctx.root), "ctest registration")


def compare_exact(left, right):
    return compare_files([(pathlib.Path(left) / f"{n}.pfm", pathlib.Path(right) / f"{n}.pfm") for n in EXACT_SCENES])


@builtin("compare-exact")
def b_compare_exact(battery, step, k, folder):
    left = battery.expand_arg(step.args["left"], step, k, folder)
    return _verdict(compare_exact(left, battery.expand_arg(step.args["right"], step, k, folder)), "exactness: five PFMs byte-identical")


def _accepted(battery, row):
    return battery.manifest.accepted_changes.get(row) or battery.manifest.accepted_changes.get(str(row)) or {}


@builtin("f15-states")
def b_f15_states(battery, step, k, folder):
    base_dir = battery.ctx.root / "build/f16-baseline/f15-check"
    run = newest_pass_run(battery.ctx.out, "8.1")
    if run is None:
        return False, "no PASS run of 8.1"
    return _verdict(f15_states(_load(base_dir / "results.json"), _load(run / "f15-check/results.json"), base_dir, run / "f15-check", _accepted(battery, 8)),
                    "f15_check states against the 01b table")


@builtin("f13-states")
def b_f13_states(battery, step, k, folder):
    run = newest_pass_run(battery.ctx.out, "9.1")
    if run is None:
        return False, "no PASS run of 9.1"
    return _verdict(f13_states(_load(battery.ctx.root / "build/f16-baseline/f13-f14/summary.json"), _load(run / "f13-f14/summary.json")), "F13/F14 states against 01b")


@builtin("covered")
def b_covered(battery, step, k, folder):
    registry = battery.registry
    live = [n for n in registry.keys if n not in registry.retired]
    lines = []
    for gate_id in step.args.get("gates", []):
        lines.append(f"{gate_id}: " + (" ".join(n for n in live if registry.keys[n]["gate"] == gate_id) or "no key"))
    for pattern in step.args.get("patterns", []):
        lines.append(f"/{pattern}/: " + (" ".join(n for n in live if re.search(pattern, n)) or "no key"))
    for name in step.args.get("keys", []):
        lines.append(f"{name}: {'in the registry' if name in registry.keys or '/rig=' in name else 'absent from the registry'}")
    return True, "\n".join([*lines, "reported only: judged in 18.C"])


def synthetic_documents(registry, drop_gate=None):
    """The synthetic all-green row-18 documents of a registry (self-test control 5): every non-retired key active and passing, every control failing."""
    plain, variant = [], []

    def make(name, spec):
        return {"key": name, "gate": spec["gate"], "kind": spec["kind"], "state": "active", "owner": spec["owner"], "gated": spec["gated"],
                "result": {"pass": True}, "controls": {c: {"fails_gate": True} for c in spec["controls"]}, "expectation": {"met": True}}
    for name, spec in registry.keys.items():
        if name in registry.retired or (drop_gate and spec["gate"] == drop_gate) or rigless_script(spec, name):
            continue
        (variant if variant_only(spec, name) else plain).append(make(name, spec))
    for name in DEFAULT_DERIVED_RIG_KEYS:
        base = registry.keys[_base_key(name)]
        if not (drop_gate and base["gate"] == drop_gate):
            plain.append(make(name, base))
    return [{"variant": None, "entries": plain}, {"variant": "overflow", "entries": variant}]


@builtin("completeness")
def b_completeness(battery, step, k, folder):
    out = battery.ctx.out
    attempt = resolve_check(out, 18, True, battery.current_attempt)
    documents, problems = [], []
    seen = set()
    for record in reversed(read_steps(out)):
        if record.row == 18 and re.fullmatch(r"18\.\d+", record.id) and record.name.endswith(f" {attempt.name}") and record.id not in seen:
            seen.add(record.id)
            copy_path = step_folder(out, record.id, record.k) / "results.json"
            if copy_path.is_file():
                documents.append(_load(copy_path))
            else:
                problems.append(f"{record.id} r{record.k}: no results.json copy")
    if not documents:
        problems.append(f"no row-18 results copies for {attempt.name}")
    exclusions = battery.manifest.exclusions.get(18) or battery.manifest.exclusions.get("18") or {}
    found = completeness(battery.registry, documents, exclusions)
    (folder / "completeness.json").write_text(json.dumps({"attempt": attempt.name, "problems": [str(p) for p in found.problems], "pending": found.data["pending"],
                                                          "listed": found.data["listed"], "excluded": found.data["excluded"]}, indent=2) + "\n")
    lines = [f"completeness of {attempt.name} over {len(documents)} document(s)", *problems, *[f"  {p}" for p in found.problems], *[f"  note: {n}" for n in found.notes],
             *[f"  gated pending: {p}" for p in found.data["pending"]], *[f"  listed (not gated): {p}" for p in found.data["listed"]]]
    return not problems and found.ok, "\n".join(lines)


@builtin("no-124")
def b_no_124(battery, step, k, folder):
    hits = []
    for top in ("shaders", "src"):
        for path in sorted((battery.ctx.root / top).rglob("*")):
            if path.is_file() and "124-byte" in path.read_text(errors="ignore"):
                hits.append(str(path))
    return not hits, "\n".join(hits) if hits else "no line of a file under shaders or src contains 124-byte"


def _o7_hold_busy(step, code, log, job, index):
    """Review 2 of WP EXCL, finding 4: a twin whose weight-2 hold timed out never ran -- the step is BUSY (HoldBusy), not a missing twin."""
    try:
        text = pathlib.Path(log).read_text(errors="replace")
    except OSError:
        text = ""
    if hold_busy(step.hold, code, text):
        raise HoldBusy(f"23.2 job {index} ({job.folder}): the weight-2 GPU hold timed out after {GPU_HOLD_WAIT_SECONDS} s (the GPU stays busy)")


@builtin("o7")
def b_o7(battery, step, k, folder):
    check = battery.check_for(23, True)
    if check is None:
        raise UsageError("23.2 refuses: no completeness line in steps.txt (run row 18 first)")
    shims = {}

    def shim(tokens):   # one shim folder per forward (row 19's family-apple9 keys: --force-family apple9)
        if tokens not in shims:
            shims[tokens] = f16_o7_shim.write_shim(folder / f"o7-bin{len(shims) or ''}", battery.ctx.bin, battery.ctx.b, tokens)
        return shims[tokens]

    reports, roots, commands = battery.o7_scope(check)
    jobs = o7_jobs(battery.registry, check, battery.ctx.bin, folder, battery.o7_keys(), shim=shim, roots=roots, reports=reports, commands=commands,
                   cwds=(battery.ctx.root,), binaries=battery.manifest.o7_binaries, base={"out": battery.ctx.out, "root": battery.ctx.root, "phase": battery.ctx.phase},
                   plan=battery.ctx.out / "plan.txt")
    lines, ok = [f"jobs {len(jobs)}: " + ", ".join(f"{kind} {sum(j.kind == kind for j in jobs)}" for kind in ("script", "command", "listed"))], True
    base = {"out": battery.ctx.out, "root": battery.ctx.root}
    expected = getattr(battery.manifest, "o7_expected_reports", {})
    seeded = set()
    only = tuple(getattr(getattr(battery, "options", None), "o7_only", ()) or ())
    if only:   # 7c 23.2: a partial re-run; every other job's folder links the previous 23.2 run's, judged again from its twins
        seeded, source = o7_seed_jobs(jobs, only, o7_rerun(battery.ctx.out), folder)
        lines.append(f"--o7-only {' '.join(only)}: {len(jobs) - len(seeded)} job(s) re-run, {len(seeded)} judged from {source}")
    for index, job in enumerate(jobs, start=1):
        if index in seeded and job.kind == "command":
            twin = folder / job.folder / "report.o7.json"
            facts = {}
            verdict = o7_expected_report(o7_twin_verdict(twin, f16_o7_shim.twin_log(twin), facts=facts), job.covers,
                                         expected, base, facts)
            met = verdict[0] not in FAIL_CLASSES
            ok = ok and met
            lines.append(f"{job.folder} (command, seeded): {verdict[0]}: {'met' if met else 'not met'}" + (f"\n  {verdict[1]}" if verdict[1] else ""))
            continue
        if job.kind == "listed":   # rows.json o7_binaries: no twin, 23.1 lists the reports O7-LISTED with the reason
            lines.append(f"{job.key} (listed, {len(job.covers)} report(s)): {job.why}")
            continue
        if job.kind == "command":   # WP EXCL: the twin of a recorded renderer command, traced, its output beside its report
            sub = folder / job.folder
            sub.mkdir(parents=True, exist_ok=True)
            twin = sub / "report.o7.json"
            code = battery.runner(battery.held(step.hold, f"{step.id}:{index:03d}", [*_lock_words(battery.ctx), *job.argv]),
                                  dict(f16_o7_shim.TRACE_ENV), job.cwd or str(battery.ctx.root), f16_o7_shim.twin_log(twin),
                                  battery.held_wait(step.hold, f16_o7_shim.TWIN_TIMEOUT))
            _o7_hold_busy(step, code, f16_o7_shim.twin_log(twin), job, index)
            facts = {}
            verdict = o7_expected_report(o7_twin_verdict(twin, f16_o7_shim.twin_log(twin), facts=facts), job.covers,
                                         expected, base, facts)
            mismatch = o7_exit_mismatch(code, f16_o7_shim.twin_log(twin))
            if mismatch and verdict[0] not in FAIL_CLASSES:   # review 2 of WP EXCL, finding 1: the exit status is part of the verdict
                verdict = "O7-MISSING", f"{mismatch}; {verdict[0]} {verdict[1]}".rstrip()
            met = verdict[0] not in FAIL_CLASSES
            ok = ok and met
            lines.append(f"{job.folder} (command, covers {len(job.covers)} report(s)): exit {code}, {verdict[0]}: {'met' if met else 'not met'}"
                         + (f"\n  {verdict[1]}" if verdict[1] else ""))
            continue
        sub = pathlib.Path(job.argv[3])   # a script job: the backend's own verdict is not 23.2's, each twin report is classed by 23.1
        if index in seeded:
            code = "seeded"
        else:
            sub.mkdir(parents=True, exist_ok=True)
            log = folder / f"{index:03d}-{sub.name}.log"
            code = battery.runner(battery.held(step.hold, f"{step.id}:{index:03d}", [*_lock_words(battery.ctx), *job.argv]), {}, str(battery.ctx.root),
                                  str(log), battery.held_wait(step.hold, step.timeout))
            _o7_hold_busy(step, code, log, job, index)
        twins = sorted(p for p in sub.rglob("*.o7.json") if p.is_file())
        verdicts = [_o7_twin_expected(p, job, p.relative_to(sub), battery.manifest.o7_controls) for p in twins]
        rendererless = o7_rendererless_control(job, battery.manifest.o7_controls)
        met = (not twins) if rendererless else (bool(twins) and all(v[0] not in FAIL_CLASSES for v in verdicts))
        ok = ok and met
        if rendererless:
            lines.append(f"{job.folder} (script {job.argv[-1]}): backend exit {code}, {len(twins)} twin report(s), declared without a renderer "
                         f"process (rows.json o7_controls: {rendererless}): {'met' if met else 'not met'}")
            lines += [f"  {p.relative_to(folder)}: {v[0]} {v[1]}" for p, v in zip(twins, verdicts) if v[1]]
            continue
        lines.append(f"{job.folder} (script{' ' + job.argv[-1] if '--control' in job.argv else ''}): backend exit {code}, {len(twins)} twin report(s), "
                     f"{[v[0] for v in verdicts]}: {'met' if met else 'not met'}")
        lines += [f"  {p.relative_to(folder)}: {v[0]} {v[1]}" for p, v in zip(twins, verdicts) if v[1]]
    return ok, "\n".join(lines) if lines else f"no row-18 report of {check.name} has gpu_allocations > 0"


def o7_seed_jobs(jobs, only, previous, folder):
    """7c 23.2 (--o7-only): the 1-based indexes of the jobs NOT re-run -- every job whose folder no `only` pattern matches (fnmatch on
    job.folder: a key, family-apple9/<key>, cmd/<hash>, rec/<hash>) -- after linking each such folder of `folder` to the previous 23.2
    run's (`previous`, o7_rerun before this run is recorded), so the new run folder holds every twin and 23.1 classes it whole.  Listed
    jobs run nothing either way.  Refuses without a previous run, on a pattern that matches no job, or when a re-run job's folder lies
    inside a linked one."""
    import fnmatch

    if previous is None:
        raise UsageError("--o7-only: no earlier 23.2 run to take the other twins from")
    previous, folder = pathlib.Path(previous), pathlib.Path(folder)
    picked = {i for i, job in enumerate(jobs, start=1) if job.kind != "listed" and any(fnmatch.fnmatchcase(job.folder, p) for p in only)}
    for pattern in only:
        if not any(job.kind != "listed" and fnmatch.fnmatchcase(job.folder, pattern) for job in jobs):
            raise UsageError(f"--o7-only {pattern}: matches no 23.2 job folder")
    rerun_folders = {jobs[i - 1].folder for i in picked}
    seeded = set()
    for i, job in enumerate(jobs, start=1):
        if job.kind == "listed" or i in picked:
            continue
        seeded.add(i)
        if job.folder in rerun_folders:   # a key's gate and control jobs share the folder: re-run both
            seeded.discard(i)
            continue
        if any(f.startswith(job.folder + "/") for f in rerun_folders):
            raise UsageError(f"--o7-only: re-run folder inside the linked {job.folder}")
        link = folder / job.folder
        if (previous / job.folder).exists() and not link.exists() and not link.is_symlink():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(previous / job.folder, target_is_directory=True)
    return seeded, previous


@builtin("allocations")
def b_allocations(battery, step, k, folder):
    ctx = battery.ctx
    check = battery.check_for(23, True)
    reports, roots, commands = battery.o7_scope(check)
    o7, o7_paths = {}, {}
    rerun = o7_rerun(ctx.out)
    if rerun is not None and check is not None:
        jobs = o7_jobs(battery.registry, check, ctx.bin, rerun, battery.o7_keys(), roots=roots, reports=reports, commands=commands, cwds=(ctx.root,),
                       binaries=battery.manifest.o7_binaries, base={"out": ctx.out, "root": ctx.root, "phase": ctx.phase}, plan=ctx.out / "plan.txt")
        o7, o7_paths = o7_classes(jobs, check, rerun, battery.manifest.o7_controls, battery.manifest.o7_listed,
                                  {"out": ctx.out, "root": ctx.root}, battery.manifest.o7_expected_reports)
    found = allocations(sorted(reports), {"out": ctx.out, "root": ctx.root, "check": check, "baseline": ctx.root / "build/f16-baseline"}, o7,
                        o7_paths, battery.manifest.o7_listed)
    listing = [f"{e['class']:12s} {e['allocations']!s:>6s} {e['path']}" + (f"  {e['detail']}" if e.get("detail") else "") for e in found.data["entries"]]
    return _verdict(found, f"gpu_allocations of {len(reports)} report(s)\n" + "\n".join(listing))


# --- actions (pre / post of a step) ---------------------------------------------------------------------------------------------------------
def _path(battery, text, step, k, folder):
    return pathlib.Path(battery.expand_arg(text, step, k, folder))


@action("copytree")
def a_copytree(battery, step, k, folder, args, text):
    src, dst = _path(battery, args["src"], step, k, folder), _path(battery, args["dst"], step, k, folder)
    if not src.is_dir():
        return [f"copytree: {src} does not exist"]
    if dst.exists():
        return [f"copytree: {dst} exists (the battery never overwrites)"]
    shutil.copytree(src, dst)
    return []


@action("copy-file")
def a_copy_file(battery, step, k, folder, args, text):
    src, dst = _path(battery, args["src"], step, k, folder), _path(battery, args["dst"], step, k, folder)
    if not src.is_file():
        return [f"copy-file: {src} does not exist"]
    if dst.exists():
        return [f"copy-file: {dst} exists (the battery never overwrites)"]
    shutil.copy2(src, dst)
    return []


@action("file-contains")
def a_file_contains(battery, step, k, folder, args, text):
    path = _path(battery, args["path"], step, k, folder)
    if not path.is_file():
        return [f"file-contains: {path} does not exist"]
    return [] if args["text"] in path.read_text(errors="replace") else [f"file-contains: {path} does not hold {args['text']}"]


@action("compare-pair")
def a_compare_pair(battery, step, k, folder, args, text):
    a, b = _path(battery, args["a"], step, k, folder), _path(battery, args["b"], step, k, folder)
    return [] if files_identical(a, b) else [f"compare-pair: {a} and {b} are not byte-identical (or one is missing)"]


@action("copy-defects")
def a_copy_defects(battery, step, k, folder, args, text):
    source, dst = _path(battery, args["folder"], step, k, folder), _path(battery, args["dst"], step, k, folder)
    problems = []
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("engine.png", "report.json"):
        if not (source / name).is_file():
            problems.append(f"copy-defects: {source / name} does not exist")
        elif (dst / name).exists():
            if not files_identical(source / name, dst / name):
                problems.append(f"copy-defects: {dst / name} exists with other bytes (the battery never overwrites)")
        else:
            shutil.copy2(source / name, dst / name)
    return problems


@action("f6-lines")
def a_f6_lines(battery, step, k, folder, args, text):
    """R13, battery triage 2026-12-02: 10.10 takes f6_check's references from the same Debug build, so every `ok:` / `FAIL:` line is judged
    (visual_check of the mesh path, forced overflow, self-checks, controls); a missing reference is a FAIL like any other."""
    problems = []
    for line in text.splitlines():
        found = re.match(r"^(ok|FAIL): (.*)$", line)
        if found and found.group(1) == "FAIL":
            problems.append(f"f6-lines: {line.strip()[:160]}")
    return problems


@action("descriptors-limit")
def a_descriptors(battery, step, k, folder, args, text):
    found = re.search(r"^descriptors: total: (\d+)$", text, re.M)
    if not found:
        return ["descriptors-limit: no `descriptors: total: N` line"]
    return [] if int(found.group(1)) <= DESCRIPTOR_LIMIT else [f"descriptors-limit: {found.group(1)} descriptors exceed {DESCRIPTOR_LIMIT} (decision 13)"]


@action("apple9")
def a_apple9(battery, step, k, folder, args, text):
    return [str(p) for p in apple9_f15(folder, _path(battery, args["baseline"], step, k, folder)).problems]


@action("compare-exact")
def a_compare_exact(battery, step, k, folder, args, text):
    return [str(p) for p in compare_exact(_path(battery, args["left"], step, k, folder), _path(battery, args["right"], step, k, folder)).problems]


@action("compare-keys")
def a_compare_keys(battery, step, k, folder, args, text):
    right = _path(battery, args["right"], step, k, folder)
    problems = []
    for key in args["keys"]:
        left_dir, right_dir = f16_check.key_dir(folder, key), f16_check.key_dir(right, key)
        if not left_dir.is_dir():
            problems.append(f"compare-keys: no key folder {left_dir}")
            continue
        problems += [f"compare-keys: {key}: {p}" for p in compare_tree(left_dir, right_dir, args["pattern"]).problems]
    return problems


@action("api-validation")
def a_api_validation(battery, step, k, folder, args, text):
    problems = []
    for key in args["keys"]:
        target = f16_check.key_dir(folder, key)
        if target.is_dir():
            problems += [f"api-validation: {key}: {p}" for p in f16_check.validation_problems(target, None)]
    return problems


@action("validation-count")
def a_validation_count(battery, step, k, folder, args, text):
    """Decision D1: the Metal message count of every key folder of a shader-validated part (f16_check writes `validate-log.txt` there and
    already ends the run with exit 6 on any message): one `validation: <key>: <n> messages` line per key in the step log, so the count is
    evidence of its own.  A problem only when a key folder has no validate-log.txt after a run that met its exit."""
    import f16_collect
    lines, problems = [], []
    for key in args["keys"]:
        target = f16_check.key_dir(folder, key, args.get("suffix", ""))
        log = target / "validate-log.txt"
        if not log.is_file():
            if target.is_dir():
                problems.append(f"validation-count: {key}: no {log.name} in {target}")
            continue
        found = f16_collect.collect_metal(target, {"log_path": str(log)})
        lines.append(f"validation: {key}: {found['unmatched_count'] if found else 0} messages")
    with open(step_log(battery.ctx.out, step.id, k), "a") as handle:
        handle.write("\n" + "\n".join(lines) + "\n")
    return problems


@action("patch-tree-ready")
def a_patch_tree_ready(battery, step, k, folder, args, text):
    """Pre of a patch-run's run: its patch tree verifies (build.json names the commit and patch, the binaries hash to it)."""
    tree = pathlib.Path(args["tree"])
    ok, why = f16_patch_build.PatchCache(battery.ctx.phase, tree.parent.parent, None, (), SPONZA_DIR).verify(tree.parent, args["commit"], args["patch_sha256"])
    return [] if ok else [f"patch-tree-ready: {why}"]


@action("write-git-show")
def a_write_git_show(battery, step, k, folder, args, text):
    dst = _path(battery, args["dst"], step, k, folder)
    code, content = battery.git("show", f"{args['rev']}:{args['path']}")
    if code != 0:
        return [f"write-git-show: git show {args['rev']}:{args['path']} failed"]
    dst.write_text(content)
    return []


@action("growth")
def a_growth(battery, step, k, folder, args, text):
    """The F16 growth of the archive build time: median(26.1, final script) / median(26.2, 06750122 script) - 1 (reported, never gated)."""
    first = newest_pass_run(battery.ctx.out, "26.1")
    if first is None:
        return ["growth: no PASS run of 26.1"]
    log = step_log(battery.ctx.out, "26.1", int(first.name[1:]))
    medians = []
    for content in (log.read_text(errors="replace") if log.is_file() else "", text):
        found = re.findall(r'"median_s": ([0-9.]+)', content)
        medians.append(float(found[-1]) if found else None)
    if None in medians or not medians[1]:
        return ["growth: no median_s in the logs of 26.1 / 26.2"]
    growth = medians[0] / medians[1] - 1
    (folder / "growth.txt").write_text(f"median 26.1 {medians[0]} s, median 26.2 {medians[1]} s, growth {growth * 100:.1f} %\n")
    print(f"archive build time growth (final script vs 06750122): {growth * 100:.1f} %")
    return []


# --- the self-test (A7) -------------------------------------------------------------------------------------------------------------------
def battery_self_test(out, inputs, image_diff, repo=None, query=None):
    """Six comparator controls, each fed a pair it MUST report; returns (lines, all six detected)."""
    query = query or default_query
    repo = pathlib.Path(repo or DEFAULT_REPO)
    out, inputs = pathlib.Path(out), pathlib.Path(inputs)
    out.mkdir(parents=True, exist_ok=True)
    baseline = inputs / "f16-baseline"

    def control_image_diff():
        code, text = query([str(image_diff), str(inputs / "reference-f16-base" / "bench1.png"), str(inputs / "reference-f16-base" / "bench2.png")], str(out), QUERY_TIMEOUT)
        return code == 1 and re.search(r"[1-9][0-9]* of [0-9]+ pixels differ", text) is not None  # tools/image_diff/image_diff.cpp:99, :106

    def control_cmp():
        a, b = baseline / "exact" / "sponza-d2.pfm", baseline / "exact" / "grid-sky.pfm"
        for path in (a, b):
            if not path.is_file():
                raise FileNotFoundError(path)
        return not files_identical(a, b)

    def control_f15_states():
        base = _load(baseline / "f15-check" / "results.json")
        candidate = copy.deepcopy(base)
        target = next(s for s in candidate["scenarios"] if s["scenario"] == "base-grid-sun")
        target["gates_pass"] = not target["gates_pass"]
        return f15_states(base, candidate, expected_red=None).names() == ["base-grid-sun"]

    def control_green_on_red():  # R8: the ticket's "red folder of ticket 04" does not exist; the CPU fact is shown in process on the real 04.py
        keys = out / "green-on-red" / "keys"
        keys.mkdir(parents=True, exist_ok=True)
        link = keys / "04.py"
        if not link.is_symlink() and not link.exists():
            link.symlink_to(repo / "tools" / "f16_keys" / "04.py")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = f16_check.main(["--evaluate", "--expect", "green", "--keys-dir", str(keys), "--out", str(out / "green-on-red" / "red"), "--only", "oit-planes-4"])
        return code == 1

    def control_completeness():
        gate_ids = ("ST-1", "ST-2", "ST-3")
        registry = f16_check.Registry()
        registry.keys = {f"st-{n}": {"gate": gid, "kind": "support", "owner": "st", "threshold": None, "controls": ["c"], "scene": "s", "gated": True}
                         for n, gid in enumerate(gate_ids, start=1)}
        registry.activated = set(registry.keys)
        positive = completeness(registry, synthetic_documents_of(registry), {}, {}, gate_ids=gate_ids, derived=())
        real = f16_check.load_registry(repo / "tools" / "f16_keys")
        kept = completeness(real, synthetic_documents(real), {}, None)
        dropped = completeness(real, synthetic_documents(real, "PYR-1"), {}, None)
        return (not positive.problems and not any("PYR-1" in str(p) for p in kept.problems) and any("PYR-1" in str(p) for p in dropped.problems))

    def control_apple9():
        source = baseline / "apple9-f15"
        copy_dir = out / "apple9-copy"
        copy_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(source.iterdir()):
            link = copy_dir / f.name
            if not link.is_symlink() and not link.exists():
                link.symlink_to(source / "texture-coat-sun-apple9.png" if f.name == "combo-all-lobes-sun-apple9.png" else f)
        return apple9_f15(copy_dir, source).names() == ["combo-all-lobes-sun"]

    lines, detected = [], 0
    for name, control in (("image_diff", control_image_diff), ("cmp", control_cmp), ("f15-states", control_f15_states), ("green-on-red", control_green_on_red),
                          ("completeness", control_completeness), ("apple9", control_apple9)):
        try:
            if control():
                detected += 1
                lines.append(f"battery-self-test: {name}: detected")
            else:
                lines.append(f"battery-self-test: comparator {name} did not detect a difference")
        except Exception as error:  # noqa: BLE001 - a control that cannot run is reported, never trusted
            lines.append(f"battery-self-test: {name}: error {type(error).__name__}: {error}")
    lines.append(f"battery-self-test: {detected} of 6 comparators detected their difference")
    return lines, detected == 6


def synthetic_documents_of(registry):
    """One all-green plain document of a small typed registry (self-test control 5, positive half)."""
    entries = [{"key": n, "gate": s["gate"], "kind": s["kind"], "state": "active", "owner": s["owner"], "gated": s["gated"], "result": {"pass": True},
                "controls": {c: {"fails_gate": True} for c in s["controls"]}, "expectation": {"met": True}} for n, s in registry.keys.items()]
    return [{"variant": None, "entries": entries}]


# --- the command line -------------------------------------------------------------------------------------------------------------------
def _parser():
    parser = argparse.ArgumentParser(prog="f16_battery.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--repo")
        p.add_argument("--manifest")
        p.add_argument("--from", dest="from_row", type=int)
        p.add_argument("--row", dest="rows", type=int, action="append", default=[])
        p.add_argument("--step", dest="steps", action="append", default=[])           # battery triage 2026-12-03: targeted rerun
        p.add_argument("--markers", choices=["required", "all"], default="required")  # which markers row 1.8 builds (brief 46a2 B4)
        p.add_argument("--allow-open-prep", action="store_true")                       # an unmet prep check is not fatal (brief 46a2 B4 0.3)
        p.add_argument("--o7-only", dest="o7_only", action="append", default=[])   # 7c 23.2: re-run only these 23.2 job folders (fnmatch)
    p = sub.add_parser("prebuild")       # closure round (attempt 7): markers and patch trees before the GPU rows
    p.add_argument("out")
    p.add_argument("--repo")
    p.add_argument("--manifest")
    p.add_argument("--markers", choices=["required", "all"], default="required")
    p.add_argument("--reuse-markers")    # an earlier battery OUT (attempt 6): its markers/<name>/root at the same commit are cloned, not rebuilt
    p.add_argument("--from", dest="from_row", type=int)
    p.add_argument("--row", dest="rows", type=int, action="append", default=[])
    p.add_argument("--step", dest="steps", action="append", default=[])
    p.add_argument("--allow-open-prep", action="store_true")
    p = sub.add_parser("self-test")
    p.add_argument("--out", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--image-diff", required=True)
    p.add_argument("--repo")
    p = sub.add_parser("check-manifest")  # brief 46a2 B1
    p.add_argument("--repo")
    p.add_argument("--manifest")
    p.add_argument("--briefs")
    p.add_argument("--brief", action="append", default=[])
    return parser


# --- prebuild (closure round, attempt 7): every marker and patch tree built before the GPU rows ----------------------------------------------
PREBUILD_WORKERS = 2                                   # heavy_lock has two weight-1 slots: two builds in parallel, never more


def prebuild_jobs(battery):
    """[(kind, name, payload)]: the markers of the selection (`--markers`), then the patch trees ((commit, patch file, sha256, label)) of every
    patch-run whose base is the root or one of those markers.  A patch tree of a marker base is built from that marker's commit."""
    markers = battery.marker_selection()
    jobs = [("marker", name, battery.manifest.marker_specs[name]["commit"]) for name in markers]
    seen = set()
    for step in [s for steps in battery.manifest.steps.values() for s in steps if s.args.get("type") == "patch-run"]:
        base = step.args["base"]
        if base != "root" and base not in battery.manifest.marker_specs:
            continue
        commit = battery.root_commit() if base == "root" else battery.manifest.marker_specs[base]["commit"]
        key = (commit, step.args["patch_sha256"])
        if key not in seen:
            seen.add(key)
            jobs.append(("patch", step.id, (commit, battery.patch_file(step.args["patch"]), step.args["patch_sha256"])))
    return jobs


def prebuild_marker(battery, name, commit, reuse_dir, run, lock, log):
    """One marker: verified -> nothing; an attempt-6 tree at the same commit -> cloned and hash-verified; else built (-j 4, heavy weight 1)."""
    ctx = battery.ctx
    if battery.marker_verified(name):
        return f"marker {name}: verified ({ctx.out / 'markers' / name / 'binary.sha256'})"
    tree = f16_patch_build.Tree(ctx.phase, run, log, lock)
    root = Context(ctx.out, ctx.phase, ctx.manifest_dir, name).marker_root()
    record_dir = ctx.out / "markers" / name
    if reuse_dir is not None and not root.exists():
        try:
            return f16_patch_build.reuse_marker(tree, name, commit, reuse_dir, root, record_dir)
        except RuntimeError as error:
            log.append(f"reuse refused: {error}")
            if root.exists():
                raise
    if not root.exists():
        tree.git("worktree", "add", "--detach", root, commit)
    elif battery.marker_root_state(name, commit) != commit:
        raise RuntimeError(f"{root} is not at {commit}")
    tree.cmd(["python3", "-I", battery.marker_presets_tool(commit, placeholder=False) or root / MARKER_PRESETS_TOOL, "--worktree", root], cwd=root)
    tree.cmd(["cmake", "--preset", "f16-reference"], cwd=root, timeout=f16_patch_build.BUILD_TIMEOUT)
    tree.cmd(f16_patch_build.build_argv(ctx.phase, f"battery:prebuild-{name}", root, MARKER_BUILD_TARGETS), cwd=root,
             timeout=f16_patch_build.BUILD_TIMEOUT)
    f16_patch_build.ensure_links(root, ctx.phase, battery.main_checkout(), (), SPONZA_DIR)
    release = root / "build" / "release"
    paths = [release / "phosphor", release / "shaders" / "phosphor.metallib", release / "shaders" / "phosphor-archive.metallib"]
    if battery.manifest.marker_specs[name]["debug"]:
        debug = root / "build" / "debug"
        tree.cmd([str(root) if word == "{ROOT}" else word for word in _configure_argv(str(debug), "Debug")], cwd=root,
                 timeout=f16_patch_build.BUILD_TIMEOUT)
        tree.cmd(["python3", "-I", ctx.phase / "tools" / "heavy_lock.py", "run", "--weight", "1", "--holder", f"battery:prebuild-{name}-debug", "--",
                  "cmake", "--build", debug, "-j", f16_patch_build.BUILD_JOBS], cwd=root, timeout=f16_patch_build.BUILD_TIMEOUT)
        paths.append(debug / "phosphor")
    write_binary_sha256(record_dir, paths)
    return f"marker {name}: built at {commit} ({len(paths)} binaries hashed)"


def prebuild(battery, reuse_dir=None, run=f16_patch_build.default_run, workers=PREBUILD_WORKERS):
    """`prebuild OUT`: every marker of the selection and every patch tree, PREBUILD_WORKERS at a time (each build takes one heavy_lock
    weight-1 slot; git commands on the shared repository are serialized).  One line per job in {O}/prebuild.jsonl, its commands and output
    in {O}/prebuild/<name>.log.  Returns (ok, lines)."""
    import concurrent.futures
    ctx = battery.ctx
    jobs = prebuild_jobs(battery)
    (ctx.out / "prebuild").mkdir(parents=True, exist_ok=True)
    lock, cache = threading.Lock(), battery.patch_cache()
    cache.run, cache.lock = run, lock
    slots = list(range(workers))
    slot_lock = threading.Lock()

    def one(job):
        kind, name, payload = job
        log, started = [], time.monotonic()
        with slot_lock:
            slot = slots.pop(0)
        try:
            if kind == "marker":
                text = prebuild_marker(battery, name, payload, reuse_dir, run, lock, log)
            else:
                commit, patch, sha = payload
                folder, how = cache.ensure(commit, patch, sha, slot, log=log)
                record = f16_patch_build.PatchCache.record(folder)
                text = f"patch {name}: {how}: {folder / 'root'} (phosphor {record['binaries']['phosphor'][:16]}...)"
            ok = True
        except (RuntimeError, OSError, UsageError) as error:
            text, ok = f"{kind} {name}: FAILED: {error}", False
        finally:
            with slot_lock:
                slots.append(slot)
        (ctx.out / "prebuild" / f"{name}.log").write_text("\n".join([*log, text]) + "\n")
        entry = {"kind": kind, "name": name, "ok": ok, "text": text, "seconds": round(time.monotonic() - started, 1),
                 "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with lock, open(ctx.out / "prebuild.jsonl", "a") as handle:
            handle.write(json.dumps(entry) + "\n")
        return ok, text

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, jobs))
    lines = [text for _, text in results] or ["prebuild: no marker and no patch-run in the plan"]
    return all(ok for ok, _ in results), lines


def run_invocation(battery, argv_text):
    ctx, options = battery.ctx, battery.options
    rows = selected_rows(options)
    if options.rows == (24,):
        battery.check_row24()
        battery.check_quiet()
    if battery.delta is None:
        battery.check_code_paths()
    if 1 not in rows:
        check_resume(ctx.out)
    if {19, 22, 23} & set(rows) and 18 not in rows and choose_attempt(ctx.out) is None:
        raise UsageError("rows 19 / 22 / 23 refuse: steps.txt has no `completeness a<N>` line to name the attempt they judge (run row 18 first)")
    plan = battery.build_plan()
    for name in battery.used_markers(plan):   # a marker built by an earlier invocation must still hash to its record (B4 "Resume")
        if name not in battery.building and (ctx.out / "markers" / name / "binary.sha256").is_file():
            check_resume(ctx.out / "markers" / name)
    ctx.out.mkdir(parents=True, exist_ok=True)
    if not (ctx.out / "head.txt").exists():
        (ctx.out / "head.txt").write_text(battery.head_sha() + "\n")
    with open(ctx.out / "plan.txt", "a") as handle:
        handle.write(f"# invocation {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {argv_text}\n" + "\n".join(battery.render_plan(plan)) + "\n")
    resume = None
    if 1 not in rows:
        later = [r for r in rows if r != 0]
        resume = options.from_row if options.from_row is not None else (min(later) if later else None)
    return battery.execute(plan, resume_from=resume)


def _dispatch(args, runner, query, read_brief, clock, argv_text):
    repo = pathlib.Path(args.repo or DEFAULT_REPO)
    if args.command == "check-manifest":
        problems, lines = check_manifest(repo, args.manifest, args.briefs, args.brief or None)
        print("\n".join(lines))
        return EXIT_FAILED if problems else EXIT_OK
    if args.command == "self-test":
        lines, ok = battery_self_test(args.out, args.inputs, args.image_diff, repo=repo, query=query)
        print("\n".join(lines))
        return EXIT_OK if ok else EXIT_FAILED
    options = Options(args.from_row, tuple(args.rows), args.markers, args.allow_open_prep, tuple(args.steps), tuple(getattr(args, "o7_only", ())))
    selected_rows(options)
    out = pathlib.Path(os.path.abspath(args.out))
    manifest_dir = args.manifest or manifest_folder(args.command, repo, out)   # B4 (R9): `run` before row 1 reads the phase copy of the manifest
    ctx = Context(out, repo, manifest_dir)
    battery = Battery(ctx, runner, query, read_brief, clock, manifest=load_manifest(ctx.manifest_dir), options=options)
    if args.command == "run" and battery.advance_root() is not None and not args.manifest:   # the root's manifest copy moved with it
        delta = battery.delta
        battery = Battery(ctx, runner, query, read_brief, clock, manifest=load_manifest(ctx.manifest_dir), options=options)
        battery.delta = delta
    if args.command == "prebuild":
        ok, lines = prebuild(battery, pathlib.Path(args.reuse_markers) if args.reuse_markers else None)
        print("\n".join(lines))
        return EXIT_OK if ok else EXIT_FAILED
    if args.command == "plan":
        battery.check_code_paths()
        print("\n".join(battery.render_plan(battery.build_plan())))
        return EXIT_OK
    return run_invocation(battery, argv_text)


def main(argv=None, runner=None, query=None, read_brief=None, clock=None):
    words = list(sys.argv[1:] if argv is None else argv)
    try:
        args = _parser().parse_args(words)
    except SystemExit as error:
        return int(error.code or 0)
    try:
        return _dispatch(args, runner, query, read_brief, clock, " ".join(words))
    except UsageError as error:
        print(f"f16_battery: {error}", file=sys.stderr)
        return EXIT_USAGE
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - any other failure after the argument checks is an internal error, never a verdict
        traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
