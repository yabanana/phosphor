"""F16 ticket 27b (brief 27b1): the runner side of the raster transport foreground test and off-screen fallback -- RAS-1 on `ras-foreground`
(frozen control `no-foreground-test`, lod 1.18 control `lod-zero`) and on `ras-offscreen` (frozen control `edge-clamp`), RAS-5 on the
off-screen class of `ras-offscreen`, the depth cross-check of the opaque depth copy, the identity keys of the two rigs, the report-only
atmosphere key, the two script keys of `ras-volume-toggle` (activation and deferral, backend `tools/f16_raster_toggle_check.py`) and the
R16 pair `ras-foreground/emitter=1@opaque` / `ras-foreground@emitter` (a routed volume next to a non-soft emitter: brief 27b R16's
argument-table assumption) -- with the rigs of `TransparencyValidation::rasterExitScenarios()`
(src/testbench/transparency_validation.{h,cpp}: ras-foreground, ras-offscreen; ras-volume-toggle is a script rig).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-exit             RAS-1 on an exit rig: the engine's own `hdr` capture against `tools/f16_raster_reference.py render` fed with the `opaque`
                        capture of the same run (need 0); routing (`EXIT_RIGS`), backdrop coverage, the pre-measurement preconditions of the
                        ticket's Fixture (the reference's own counts, never the engine's), and for the emitter variant the evidence
                        `particles.drawn_last >= 1` of the own report.  Under brief 26's F4 (ii) the overflow column is not applicable.
  ras5-fallback         RAS-5: `e` over the ROI pixels whose exit point is off screen (class 4 of the reference's `classes.pfm`), p99 against
                        `gates.ras5`; its control `edge-clamp`.
  ras-depth             the engine's `opaque-depth` capture against the reference's ray-cast depth over the ROI (relative 1e-5); its control
                        scales the engine depth by 1.0001.
  ras-atmosphere-report report-only: the off-screen rig under `--atmosphere on` beside the plain capture; finite and non-negative, per-class
                        mean luminance.
`ras-identity` (`@mirrored`, `@async`, `@transients`) is registered by tools/f16_keys/26.py and evaluates the keys of this module as well.
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py, tools/f16_raster_compare.py and
tools/f16_raster_reference.py are imported inside the evaluators (an ImportError is a RuntimeError naming the command), and any other failure
after the argument checks is an invalid run (RuntimeError, verdict 3).  No number appears in KEYS; the thresholds come from
tools/f16_thresholds.json through f16_reference.
"""
import importlib.util
import json
import pathlib
import re
import sys

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

# Copied from tools/f16_keys/25b.py:35-42 (registry modules are loaded by path, never imported; the test compares them).
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
VARIANT_EXTRA = {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"], "@transients": ["--debug-graph-transients"]}
MIRROR_FIELD = "/mirror=1"
# The ticket's `ras-foreground@rt` arguments (equal to tools/f16_keys/26.py:38; accepted: --lighting restir, --shadows rt and --reflections rt
# need --rt on, src/core/launch_options.cpp:1379, :1386-1387).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
ATMOSPHERE_EXTRA = ["--atmosphere", "on"]
# The ticket's pre-measurement numbers ("Fixture": not decision-12 thresholds): the reference's own counts must reach them, else the run is
# void and the rig is widened, never the threshold.
FOREGROUND_MIN = 1500
SILHOUETTE_MAX_FRACTION = 0.01
OFFSCREEN_MIN = 5000
FADE_MIN = 2000
# The ticket's acceptance of the depth cross-check (relative 1e-5 over every ROI pixel) and the scale of its control (relative 1e-4).
DEPTH_RELATIVE = 1e-5
DEPTH_CONTROL_SCALE = 1.0001
# (checker, routed instances: `transparency.raster_transport_instances`, src/diagnostics/bench_report.cpp:236) of each exit rig; the emitter
# variant's rig is `ras-foreground` (`_inputs` takes `spec["scene"].split("/")[0]`, as tools/f16_keys/25b.py:138).
EXIT_RIGS = {"ras-foreground": ("narrow", 1), "ras-offscreen": ("wide", 1)}
EMITTER_FIELD = "emitter=1"

# f16-keys begin
KEYS = {
    "ras-foreground@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@model": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": ["lod-zero", "no-foreground-test"], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-offscreen@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-offscreen@fallback": {"gate": "RAS-5", "kind": "ras5-fallback", "owner": "27b", "threshold": "ras5", "controls": ["edge-clamp"], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-offscreen@model": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": ["edge-clamp"], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-foreground@rt-opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt", "--capture-linear-signal", "opaque"]},
    "ras-foreground@rt": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": [], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@rt-opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]},
    "ras-foreground/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@mirrored": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": "ras1", "controls": [], "scene": "ras-foreground/mirror=1", "gated": True, "needs": ["ras-foreground@model", "ras-foreground/mirror=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-foreground@async": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-foreground@transients": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-offscreen@async": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-offscreen@transients": {"gate": None, "kind": "ras-identity", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": True, "needs": ["ras-offscreen@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-offscreen@atmosphere": {"gate": None, "kind": "ras-atmosphere-report", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-offscreen", "gated": False, "needs": ["ras-offscreen@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--atmosphere", "on"]},
    "ras-foreground@depth": {"gate": None, "kind": "ras-depth", "owner": "27b", "threshold": None, "controls": ["depth-scaled"], "scene": "ras-foreground", "gated": True, "needs": ["ras-foreground@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque-depth"]},
    "ras-volume-toggle@activation": {"gate": None, "kind": "script", "owner": "27b", "threshold": None, "controls": ["no-toggle"], "scene": None, "gated": True, "script": "tools/f16_raster_toggle_check.sh", "rig": "activation"},
    "ras-volume-toggle@deferral": {"gate": None, "kind": "script", "owner": "27b", "threshold": None, "controls": ["pipeline-sync"], "scene": None, "gated": True, "script": "tools/f16_raster_toggle_check.sh", "rig": "deferral"},
    "ras-foreground/emitter=1@opaque": {"gate": None, "kind": "support", "owner": "27b", "threshold": None, "controls": [], "scene": "ras-foreground/emitter=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@emitter": {"gate": "RAS-1", "kind": "ras1-exit", "owner": "27b", "threshold": "ras1", "controls": ["no-foreground-test"], "scene": "ras-foreground/emitter=1", "gated": True, "needs": ["ras-foreground/emitter=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
}
# f16-keys end

# The two placeholders this ticket retires, then the fourteen judged keys of this module in key order (the five support captures need no
# activation).
ACTIVATES = ["pending:RAS-1:27b", "pending:RAS-5:27b", "ras-foreground@model", "ras-offscreen@fallback", "ras-offscreen@model", "ras-foreground@rt",
             "ras-foreground@mirrored", "ras-foreground@async", "ras-foreground@transients", "ras-offscreen@async", "ras-offscreen@transients",
             "ras-offscreen@atmosphere", "ras-foreground@depth", "ras-volume-toggle@activation", "ras-volume-toggle@deferral",
             "ras-foreground@emitter"]


def _stub(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


KINDS = {"ras1-exit": _stub, "ras5-fallback": _stub, "ras-depth": _stub, "ras-atmosphere-report": _stub}
