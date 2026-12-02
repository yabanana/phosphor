"""F16 ticket 29 (brief 29a1): the runner side of dispersion on the raster transport -- RAS-6 on the rig `ras-dispersion` (one pyramid tap
per colour channel, `tools/f16_raster_reference.py render --dispersion`, frozen control `single-ior`), its variants, the RT / probes identity
keys (the parameter is ignored there), the identity keys of the rig, the reported dispersive liquid row of ticket 28 and the cost capture of
the budget glass made dispersive -- with the rigs of `TransparencyValidation::rasterDispersionScenarios()`
(src/testbench/transparency_validation.{h,cpp}: ras-dispersion, ras-budget-pane/thickness=0.05/dispersion=1,
ras-liquid-flat-bed/dispersion=20).

RED STUB (brief 29a1 step 1): the kinds below return a failing stub result; step 2 replaces them.
"""
import re

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

# Copied from tools/f16_keys/27.py:29-37 (registry modules are loaded by path, never imported; the test compares them).
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
VARIANT_EXTRA = {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"], "@transients": ["--debug-graph-transients"]}
MIRROR_FIELD = "/mirror=1"
RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
INSTANCE_FLAG_MIRRORED = 8  # src/renderer/gpu_types.h:50 (1u << 3), as tools/f16_keys/26.py:46
# Routed instances (`transparency.raster_transport_instances`, src/diagnostics/bench_report.cpp:236) of the rig: the two slabs.
DISPERSION_RIG = {"ras-dispersion": 2}
# The ticket's RT command (`--transmission rt --rt on --reflections rt --lighting-seed 1 --frames 128 --capture-linear-accumulate 112`): the
# capture frame is the last of the 128 frames, the accumulation 112 <= 127 + 1 (src/core/launch_options.cpp:1410); `--transmission rt`
# needs `--rt on` (src/core/launch_options_f16.cpp:203).
RT_TRANSPORT_EXTRA = ["--transmission", "rt", "--rt", "on", "--reflections", "rt", "--lighting-seed", "1", "--frames", "128",
                      "--capture-linear-frame", "127", "--export-reference-frame", "127", "--capture-linear-accumulate", "112"]
# The ticket's probes command (`--rt off --transmission probes --reflections probes --lighting-denoise off`): reflections stay on, so
# src/core/launch_options.cpp:1407 does not refuse `--lighting-denoise off`; probes needs `--rt off` (launch_options_f16.cpp:204-205).
PROBES_EXTRA = ["--transmission", "probes", "--rt", "off", "--reflections", "probes", "--lighting-denoise", "off"]
# The two captures the RAS-6 rows of tools/f16_keys/04.py (scene None) read by name (RB11): the rig's hdr capture and its opaque capture.
MODEL_CAPTURES = ("ras-dispersion", "ras-dispersion@opaque")

# f16-keys begin
KEYS = {
    "ras-dispersion": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-dispersion@opaque": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-dispersion@rt-opaque": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt", "--capture-linear-signal", "opaque"]},
    "ras-dispersion@rt": {"gate": "RAS-6", "kind": "ras6-dispersion", "owner": "29", "threshold": "ras6", "controls": ["single-ior"], "scene": "ras-dispersion", "gated": True, "needs": ["ras-dispersion@rt-opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]},
    "ras-dispersion@opaque-apple9": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--force-family", "apple9", "--capture-linear-signal", "opaque"]},
    "ras-dispersion@apple9": {"gate": "RAS-6", "kind": "ras6-dispersion", "owner": "29", "threshold": "ras6", "controls": ["single-ior"], "scene": "ras-dispersion", "gated": True, "needs": ["ras-dispersion@opaque-apple9"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--force-family", "apple9"]},
    "ras-dispersion/mirror=1@opaque": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion/mirror=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-dispersion@mirrored": {"gate": None, "kind": "ras6-dispersion", "owner": "29", "threshold": "ras6", "controls": [], "scene": "ras-dispersion/mirror=1", "gated": True, "needs": ["ras-dispersion/mirror=1@opaque", "ras-dispersion"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-dispersion@async": {"gate": None, "kind": "ras-identity", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": True, "needs": ["ras-dispersion"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-async-compute"]},
    "ras-dispersion@transients": {"gate": None, "kind": "ras-identity", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": True, "needs": ["ras-dispersion"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--debug-graph-transients"]},
    "ras-dispersion/dispersion=0": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion/dispersion=0", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-dispersion/dispersion=0@rt-transport": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion/dispersion=0", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--lighting-seed", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-dispersion@rt-transport": {"gate": None, "kind": "ras6-ignored", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": True, "needs": ["ras-dispersion/dispersion=0@rt-transport"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--lighting-seed", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-dispersion/dispersion=0@probes": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion/dispersion=0", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "probes", "--rt", "off", "--reflections", "probes", "--lighting-denoise", "off"]},
    "ras-dispersion@probes": {"gate": None, "kind": "ras6-ignored", "owner": "29", "threshold": None, "controls": [], "scene": "ras-dispersion", "gated": True, "needs": ["ras-dispersion/dispersion=0@probes"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "probes", "--rt", "off", "--reflections", "probes", "--lighting-denoise", "off"]},
    "ras-budget-pane/thickness=0.05/dispersion=1@load-raster": {"gate": None, "kind": "support", "owner": "29", "threshold": None, "controls": [], "scene": "ras-budget-pane/thickness=0.05/dispersion=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
}
# f16-keys end

# The two RAS-6 rows of tools/f16_keys/04.py (re-kinded there, scene None), the four keys of this module that are judged, then 28's row 11.
ACTIVATES = ["ras-dispersion@model", "ras-dispersion@overflow", "ras-dispersion@rt", "ras-dispersion@apple9", "ras-dispersion@mirrored",
             "ras-dispersion@async", "ras-dispersion@transients", "ras-dispersion@rt-transport", "ras-dispersion@probes",
             "ras-liquid-flat-bed/dispersion=20"]


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def _stub(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras6_dispersion(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras6_ignored(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras4_liquid_dispersion(context, name, spec, folder):
    return _stub(context, name, spec, folder)


KINDS = {"ras6-dispersion": ras6_dispersion, "ras6-ignored": ras6_ignored, "ras4-liquid-dispersion": ras4_liquid_dispersion}
