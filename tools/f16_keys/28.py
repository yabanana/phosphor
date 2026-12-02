"""F16 ticket 28 (brief 28a1): the runner side of liquids with a scene-depth thickness -- RAS-4 on the flat-bed rigs `ras-liquid-flat-bed` and
`ras-liquid-flat-bed/hint=0` (the closed form of a plane-parallel layer, `tools/f16_raster_reference.py liquid`, frozen control
`thickness-from-hint`), the identity and report-only keys of the rig, the budget glass made liquid (`ras-budget-pane/liquid=1`, a cost capture)
and the pending row of ticket 29's dispersive check -- with the rigs of `TransparencyValidation::rasterLiquidScenarios()`
(src/testbench/transparency_validation.{h,cpp}).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras4-liquid        RAS-4: the engine's own `hdr` capture against the closed form of `tools/f16_raster_reference.py liquid` over the water
                     ROI (the reference reads no opaque capture: the bed is unlit and the form is absolute); routing (one routed liquid) and,
                     for the `@rt` key, the effective transmission `rt`; its control `thickness-from-hint`.  Under brief 26's F4 (ii) the
                     overflow run is not applicable.
  ras4-mirrored      `@mirrored`: byte identity of the mirrored run with the rig, else the pre-declared RAS-4 fallback on the own capture.
  ras4-fog-report    report-only: the fogged rig beside the unfogged capture (finite, non-negative, ROI luminance statistics, two 8-bit images).
  ras4-route-report  report-only: the `--transparency off` run (`transparency.effective`, the routed count, the image's finiteness).
`ras-identity` (`@async`, `@transients`) is registered by tools/f16_keys/26.py and evaluates the keys of this module as well;
`ras4-liquid-dispersion` (key 11, scene None) belongs to ticket 29.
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
FOG_EXTRA = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
             "--debug-lighting", "1"]
MIRROR_FIELD = "/mirror=1"
# The ticket's "a liquid is routed in every mode": R11 with `--transmission auto`.
R11_AUTO = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]
# The ticket's `ras-liquid-flat-bed@rt` (accepted: --lighting restir and --shadows rt need --rt on, src/core/launch_options.cpp:1379, :1386;
# --transmission auto stays: the raster transport still draws the liquid).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir"]
# Routed instances / materials of the rig (`transparency.raster_transport_instances` / `_materials`, src/diagnostics/bench_report.cpp:235-236): the water.
LIQUID_ROUTED = 1

# f16-keys begin
KEYS = {
    "ras-liquid-flat-bed": {"gate": "RAS-4", "kind": "ras4-liquid", "owner": "28", "threshold": "ras4", "controls": ["thickness-from-hint"], "scene": "ras-liquid-flat-bed", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-liquid-flat-bed/hint=0": {"gate": "RAS-4", "kind": "ras4-liquid", "owner": "28", "threshold": "ras4", "controls": ["thickness-from-hint"], "scene": "ras-liquid-flat-bed/hint=0", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-liquid-flat-bed@rt": {"gate": "RAS-4", "kind": "ras4-liquid", "owner": "28", "threshold": "ras4", "controls": [], "scene": "ras-liquid-flat-bed", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--rt", "on", "--shadows", "rt", "--lighting", "restir"]},
    "ras-liquid-flat-bed/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "28", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--capture-linear-signal", "opaque"]},
    "ras-liquid-flat-bed@mirrored": {"gate": None, "kind": "ras4-mirrored", "owner": "28", "threshold": "ras4", "controls": [], "scene": "ras-liquid-flat-bed/mirror=1", "gated": True, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-liquid-flat-bed@async": {"gate": None, "kind": "ras-identity", "owner": "28", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": True, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-async-compute"]},
    "ras-liquid-flat-bed@transients": {"gate": None, "kind": "ras-identity", "owner": "28", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": True, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-graph-transients"]},
    "ras-liquid-flat-bed@fog": {"gate": None, "kind": "ras4-fog-report", "owner": "28", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": False, "needs": ["ras-liquid-flat-bed"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1"], "folder_extra": ["--volume-oracle", "oracle"]},
    "ras-liquid-flat-bed@transparency-off": {"gate": None, "kind": "ras4-route-report", "owner": "28", "threshold": None, "controls": [], "scene": "ras-liquid-flat-bed", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--transparency", "off"]},
    "ras-budget-pane/liquid=1@load-raster": {"gate": None, "kind": "support", "owner": "28", "threshold": None, "controls": [], "scene": "ras-budget-pane/liquid=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
    "ras-liquid-flat-bed/dispersion=20": {"gate": None, "kind": "ras4-liquid-dispersion", "owner": "29", "threshold": None, "controls": [], "scene": None, "gated": False},
}
# f16-keys end

ACTIVATES = ["pending:RAS-4:28", "ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0", "ras-liquid-flat-bed@rt", "ras-liquid-flat-bed@mirrored",
             "ras-liquid-flat-bed@async", "ras-liquid-flat-bed@transients", "ras-liquid-flat-bed@fog", "ras-liquid-flat-bed@transparency-off"]


def _stub(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras4_liquid(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras4_mirrored(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras4_fog_report(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras4_route_report(context, name, spec, folder):
    return _stub(context, name, spec, folder)


KINDS = {"ras4-liquid": ras4_liquid, "ras4-mirrored": ras4_mirrored, "ras4-fog-report": ras4_fog_report, "ras4-route-report": ras4_route_report}
