"""F16 ticket 27 (brief 27a1): the runner side of raster transport through volumes -- RAS-1 on the volume rig `ras-volume-slab` (the
exit-point lookup, with its frozen feature control `no-offset`), RAS-3 on `ras-absorption` (the closed form `c^(x/d)`), the identity keys
of the volume rig and the report-only fogged volume rig -- with the rigs of `TransparencyValidation::rasterVolumeScenarios()`
(src/testbench/transparency_validation.{h,cpp}: ras-volume-slab, ras-absorption, and ras-budget-pane/thickness=0.05).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-volume     RAS-1 on a volume rig: the engine's own `hdr` capture against `tools/f16_raster_reference.py render` fed with the `opaque`
                  capture of the same run (need 0); routing (`VOLUME_RIGS`), backdrop coverage and per-slab statistics (the slabs' projections are
                  the two halves of the image).  `@mirrored` (key 6) adds the mirrored-instance evidence and REPORTS the ticket's 0 px against
                  the unmirrored capture (need 1; never gated).
  ras-double-sided 0 ULP of `ras-volume-slab/double-sided=1` against `ras-volume-slab@model`, with the material-flag evidence of the snapshots.
  ras3-absorption RAS-3: the closed form `b = C * c^(0.1 / d)` per pane against the engine's `ras-absorption` capture (need 0 = the
                  `/clear=1` twin C), its control `attenuation-distance-doubled`.
  ras-fog-report  report-only: the fogged volume rig beside the unfogged capture; finite and non-negative, per-half luminance statistics.
`ras-identity` (`@async`, `@transients`) is registered by tools/f16_keys/26.py and evaluates the keys of this module as well.
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py and tools/f16_raster_compare.py are imported inside
the evaluators (an ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an invalid run
(RuntimeError, verdict 3).  No number appears in KEYS; the thresholds come from tools/f16_thresholds.json through f16_reference.
"""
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
# The ticket's `ras-volume-slab@rt` arguments (equal to tools/f16_keys/26.py:38; accepted: --lighting restir, --shadows rt and
# --reflections rt need --rt on, src/core/launch_options.cpp:1379, :1386-1387).
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
INSTANCE_FLAG_MIRRORED = 8  # src/renderer/gpu_types.h:50 (1u << 3), as tools/f16_keys/26.py:46
# Routed instances (`transparency.raster_transport_instances`, src/diagnostics/bench_report.cpp:236) of each volume rig: the two slabs, the six slabs.
VOLUME_RIGS = {"ras-volume-slab": 2, "ras-absorption": 6}
# ras-absorption (the ticket's Fixture, TransparencyValidation::AbsorptionX / AbsorptionY0 / AbsorptionY1 / AbsorptionSide / AbsorptionDepth):
# the slabs' centres (x, y) at z = 0 in the bench's creation order k = 3 r + c, half of the 0.6 m front face, the front face's z (half of the
# 0.1 m depth), the attenuation colour per row and the attenuation distance per column, the path length (thickness factor 1.0 x scale 0.1).
ABSORPTION_PANES = ((-0.8, 0.6), (0.0, 0.6), (0.8, 0.6), (-0.8, 1.4), (0.0, 1.4), (0.8, 1.4))
ABSORPTION_HALF = 0.3
ABSORPTION_FRONT_Z = 0.05
ABSORPTION_COLOURS = ((0.5, 0.75, 1.0), (1.0, 0.65, 0.4))
ABSORPTION_DISTANCES = (0.05, 0.1, 0.3)
ABSORPTION_PATH = 0.1

# f16-keys begin
KEYS = {
    "ras-volume-slab@opaque": {"gate": None, "kind": "support", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-volume-slab@model": {"gate": "RAS-1", "kind": "ras1-volume", "owner": "27", "threshold": "ras1", "controls": ["lod-zero", "no-offset"], "scene": "ras-volume-slab", "gated": True, "needs": ["ras-volume-slab@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-volume-slab@rt-opaque": {"gate": None, "kind": "support", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt", "--capture-linear-signal", "opaque"]},
    "ras-volume-slab@rt": {"gate": "RAS-1", "kind": "ras1-volume", "owner": "27", "threshold": "ras1", "controls": [], "scene": "ras-volume-slab", "gated": True, "needs": ["ras-volume-slab@rt-opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]},
    "ras-volume-slab/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-volume-slab@mirrored": {"gate": None, "kind": "ras1-volume", "owner": "27", "threshold": "ras1", "controls": [], "scene": "ras-volume-slab/mirror=1", "gated": True, "needs": ["ras-volume-slab/mirror=1@opaque", "ras-volume-slab@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-volume-slab/double-sided=1": {"gate": None, "kind": "ras-double-sided", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab/double-sided=1", "gated": True, "needs": ["ras-volume-slab@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-volume-slab@async": {"gate": None, "kind": "ras-identity", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab", "gated": True, "needs": ["ras-volume-slab@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-volume-slab@transients": {"gate": None, "kind": "ras-identity", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab", "gated": True, "needs": ["ras-volume-slab@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-volume-slab@fog": {"gate": None, "kind": "ras-fog-report", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab", "gated": False, "needs": ["ras-volume-slab@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1"], "folder_extra": ["--volume-oracle", "oracle"]},
    "ras-absorption/clear=1": {"gate": None, "kind": "support", "owner": "27", "threshold": None, "controls": [], "scene": "ras-absorption/clear=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-absorption": {"gate": "RAS-3", "kind": "ras3-absorption", "owner": "27", "threshold": "ras3", "controls": ["attenuation-distance-doubled"], "scene": "ras-absorption", "gated": True, "needs": ["ras-absorption/clear=1"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-budget-pane/thickness=0.05@load-raster": {"gate": None, "kind": "support", "owner": "27", "threshold": None, "controls": [], "scene": "ras-budget-pane/thickness=0.05", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
}
# f16-keys end

# The two placeholders this ticket retires (RAS-1 stays pending on tickets 27b and 28), then the eight judged keys of this module (the five
# support captures need no activation).
ACTIVATES = ["pending:RAS-1:27", "pending:RAS-3:27", "ras-volume-slab@model", "ras-volume-slab@rt", "ras-volume-slab@mirrored",
             "ras-volume-slab/double-sided=1", "ras-volume-slab@async", "ras-volume-slab@transients", "ras-volume-slab@fog", "ras-absorption"]


def ras1_volume(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras_double_sided(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras3_absorption(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras_fog_report(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


KINDS = {"ras1-volume": ras1_volume, "ras-double-sided": ras_double_sided, "ras3-absorption": ras3_absorption, "ras-fog-report": ras_fog_report}
