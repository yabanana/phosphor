"""F16 ticket 26 (brief 26a1): the runner side of raster transport of thin-walled glass -- the matrix variants of RAS-1, the identity
proofs, `ras-thin-overlap`, `route-glass@model` and the M1 judge -- and the activation of 25b's keys 22-25.

This module activates the four keys 25b listed for ticket 26 (`ras-thin-rough@model`, `ras-blended-pane@model`,
`ras-thin-smooth@physics-mitsuba`, `ras-thin-smooth@physics-rt`), retires `pending:RAS-1:26` and `pending:RAS-2:26` (RAS-2 becomes active;
RAS-1 stays pending on tickets 27, 27b and 28) and lands its own eleven judged keys (ACTIVATES).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-variant  RAS-1 on a matrix variant: the variant is the last `@` part of the key name (no registry field, R5).  `overflow` is evaluated
                in a `--variant overflow` run (the forcing is the runner's switch, not an extra: its capture expects exit 1), `apple9` and `rt`
                check that the flag took effect in the own and the need's report; the model is 25b's `ras1_model` (loaded by path) against the
                reference fed with the `opaque` capture of the same run (need 0), or, under OVERFLOW_MODEL = "scalar", the scalar row.  Every
                variant also records the opaque-image identity outside the glass (published; for `rt` a difference voids the comparison).
  ras-identity  `async`, `transients`: byte identity with the plain capture (need 0) and the probe's PASS line; `mirrored`: byte identity
                with the rig first, else the pre-declared RAS-1 fallback against the mirrored run's own opaque capture (R20).
  ras-overlap   `ras-thin-overlap`: no negative and no non-finite pixel, five routed instances, the declared two-row model published.
  m1-roi        the M1 comparison of `route-mixed@m1` and `route-glass@m1` (forced overflow): 0 ULP over the image rows of
                `f16_route_check.MIXED_COMPARED_ROWS`, else the OVF-1 lit rule over the transmissive-surface pixels of those rows.
The helpers are `tools/f16_raster_layers.py`.  Module level is stdlib only (plan mode runs without numpy); numpy and the tools are imported
inside the evaluators (an ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an invalid
run (RuntimeError, verdict 3).  No number appears in KEYS; the thresholds come from tools/f16_thresholds.json through f16_reference.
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
# The ticket's `ras-thin-smooth@rt` arguments (accepted: --lighting restir, --shadows rt and --reflections rt need --rt on,
# src/core/launch_options.cpp:1379, :1386-1387).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
OVERFLOW_MODEL = "pyramid"  # brief 26 review F4 (ii): "scalar" in the same commit that applies the indexed pyramidLevels = 0 fallback (brief 26a1 R8)
# The image rows of 24b1's route-mixed comparison (tools/f16_route_check.py:67): a superset of the opaque-alpha glass objects, below the blended pane.
M1_ROWS = (240, 720)
NOT_SERVED = "overflow skip not served"  # src/renderer/overflow_skip.cpp:46: `<pass>: overflow skip not served (...`
# ASYNC-COMPUTE frames=... PASS|FAIL (src/platform/metal/async_compute_probe.cpp:170), GRAPH-TRANSIENTS frames=... PASS|FAIL
# (src/platform/metal/graph_debug_passes.cpp:192).
PROBES = {"async": "ASYNC-COMPUTE ", "transients": "GRAPH-TRANSIENTS "}
INSTANCE_FLAG_MIRRORED = 8  # src/renderer/gpu_types.h:50 (1u << 3)
RAS1_VARIANTS = ("overflow", "apple9", "rt")
IDENTITY_VARIANTS = ("async", "transients", "mirrored")

# f16-keys begin
KEYS = {
    "ras-thin-rough@opaque-apple9": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--force-family", "apple9", "--capture-linear-signal", "opaque"]},
    "ras-thin-smooth@opaque-rt": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt", "--capture-linear-signal", "opaque"]},
    "ras-blended-pane@opaque-rt": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--rt", "on", "--capture-linear-signal", "opaque"]},
    "ras-thin-overlap@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-overlap", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-thin-overlap/back=1@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-overlap/back=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "route-glass@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "route-glass", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "route-mixed@m1": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "route-mixed", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "route-glass@m1": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "route-glass", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@overflow": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero"], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-blended-pane@overflow": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero", "coverage-ignored"], "scene": "ras-blended-pane", "gated": True, "needs": ["ras-blended-pane@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@apple9": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero"], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@opaque-apple9"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--force-family", "apple9"]},
    "ras-thin-smooth@rt": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["tint-removed"], "scene": "ras-thin-smooth", "gated": True, "needs": ["ras-thin-smooth@opaque-rt"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]},
    "ras-blended-pane@rt": {"gate": "RAS-1", "kind": "ras1-variant", "owner": "26", "threshold": "ras1", "controls": ["lod-zero", "coverage-ignored"], "scene": "ras-blended-pane", "gated": True, "needs": ["ras-blended-pane@opaque-rt"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--rt", "on"]},
    "ras-thin-rough@async": {"gate": None, "kind": "ras-identity", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-thin-rough@transients": {"gate": None, "kind": "ras-identity", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-thin-smooth@mirrored": {"gate": None, "kind": "ras-identity", "owner": "26", "threshold": "ras1", "controls": [], "scene": "ras-thin-smooth/mirror=1", "gated": True, "needs": ["ras-thin-smooth@model", "ras-thin-smooth/mirror=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-overlap": {"gate": None, "kind": "ras-overlap", "owner": "26", "threshold": "ras1", "controls": [], "scene": "ras-thin-overlap", "gated": True, "needs": ["ras-thin-overlap@opaque", "ras-thin-smooth@opaque", "ras-thin-overlap/back=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "route-glass@model": {"gate": "RAS-1", "kind": "ras1-model", "owner": "26", "threshold": "ras1", "controls": [], "scene": "route-glass", "gated": False, "needs": ["route-glass@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "route-mixed@m1-roi": {"gate": None, "kind": "m1-roi", "owner": "26", "threshold": "ovf1", "controls": [], "scene": "route-mixed", "gated": True, "own_capture": False, "needs": ["route-mixed@m1", "route-glass@m1"]},
    "ras-thin-smooth/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "26", "threshold": None, "controls": [], "scene": "ras-thin-smooth/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
}
# f16-keys end

ACTIVATES = []  # RED STUB (brief 26a1 step 1): the code commit fills it


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/15a.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _tools():
    try:
        import numpy as np
        tools = str(pathlib.Path(__file__).resolve().parents[1])
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference as ref
        import f16_raster_compare as compare
        import f16_raster_layers as layers
    except ImportError as error:
        raise RuntimeError(f"the raster kinds need numpy, tools/f16_reference.py, tools/f16_raster_compare.py and tools/f16_raster_layers.py "
                           f"({error}); run the runner as: {UV_COMMAND}") from error
    return np, ref, compare, layers


def _keys_25b():
    """25b's module (its `ras1_model` is reused, nothing duplicated), loaded by path as the registry loads every module."""
    spec = importlib.util.spec_from_file_location("f16_keys_25b_for_26", pathlib.Path(__file__).with_name("25b.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _stub(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras1_variant(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras_identity(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras_overlap(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def m1_roi(context, name, spec, folder):
    return _stub(context, name, spec, folder)


KINDS = {"ras1-variant": ras1_variant, "ras-identity": ras_identity, "ras-overlap": ras_overlap, "m1-roi": m1_roi}
