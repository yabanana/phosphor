"""F16 ticket 25b (brief 25b): the raster-transport keys of decision 12 -- RAS-1 model, RAS-2 physics, the measured residual of the
declared terms, the support captures and the absence key -- with the four thin rigs of ticket 04's bench
(`TransparencyValidation::rasterScenarios()`: ras-thin-smooth, ras-thin-rough, ras-blended-pane, ras-budget-pane).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras1-model    RAS-1: the engine's own `hdr` capture against `tools/f16_raster_reference.py render` fed with the `opaque` capture of the same
                run (need 0), mean / p99 of `e` over the glass ROI against `gates.ras1`; each control (`lod-zero`, `coverage-ignored`) is the
                same tool run with `--control NAME` and must exceed the gate.  Routing (`transparency.raster_transport_instances`) and backdrop
                coverage are checked for the rigs of `f16_raster_compare.PANES` only.
  ras2-mitsuba  RAS-2: the raster capture against Mitsuba 3.9.1 (`tools/f15_transmission_reference.py`, seeds 1 and 2: the noise rule), mean /
                p95 against `gates.ras2`; the F15 RT capture of need 0 must meet the F15 transmission gate against the same Mitsuba image.
  ras2-rt       RAS-2: the raster capture against the engine's F15 RT transport (needs: seed 1, seed 2, the untinted control).
  ras-residual  the residual of the declared reflection and weight terms (`--transmission auto`, exact module, and the fast module) against
                the tool's `--control background-env` image; report-only (RB17).
  ras-bg-absence the `/bg=1` twin reports no Transparency pass and no pyramid.
Variant suffixes (declared here as engine-argument lists, run by tickets 26, 26b, 27, 27b, 28, 29): `@apple9`, `@async`, `@transients`
(`VARIANT_EXTRA`), `@fog` (`FOG_EXTRA`; the consumer appends `--volume-oracle <dir>`; report-only), `@mirrored` (`MIRROR_FIELD`, a suffix of
the rig's scene), `@overflow` = the runner's `--variant overflow` (NOT an extra: its capture expects exit 1) and `@rt` per consuming ticket
(`ras-blended-pane@rt` = `["--rt", "on", "--transmission", "auto"]`).  Keys 22-25 (the gated RAS-1 / RAS-2 keys) are owned by ticket 26,
which turns them green; this module activates its own keys and retires `pending:RAS-1:25b`.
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

# The common arguments R11 (the base command of tools/f16_check.py supplies the rest): the rigs declare an environment of 0.5, which the
# launcher accepts only with --lighting-denoise custom (src/core/launch_options.cpp:1407); --transmission raster needs --transparency on.
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
# The F15 RT transport convention (tools/f15_check.py:261-265); each key adds its own --lighting-seed (1 or 2).
F15_RT_EXTRA = ["--lighting-denoise", "off", "--specular-ms", "on", "--transmission", "rt", "--rt", "on", "--reflections", "rt",
                "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]
VARIANT_EXTRA = {"@apple9": ["--force-family", "apple9"], "@async": ["--debug-async-compute"], "@transients": ["--debug-graph-transients"]}
FOG_EXTRA = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
             "--debug-lighting", "1"]
MIRROR_FIELD = "/mirror=1"

# f16-keys begin
KEYS = {
    "ras-thin-smooth@opaque": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-thin-rough@opaque": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-blended-pane@opaque": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--capture-linear-signal", "opaque"]},
    "ras-thin-smooth@f15-rt-seed1": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "off", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-thin-smooth@f15-rt-seed2": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "off", "--specular-ms", "on", "--lighting-seed", "2", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-thin-smooth/untinted=1@f15-rt-seed1": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth/untinted=1", "gated": False, "extra": ["--lighting-denoise", "off", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--reflection-samples", "8", "--frames", "128", "--capture-linear-frame", "127", "--capture-linear-accumulate", "112"]},
    "ras-thin-smooth@declared-residual-fast": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-material-module", "fast"]},
    "ras-thin-rough@declared-residual-fast": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--debug-material-module", "fast"]},
    "ras-thin-smooth@load-raster": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-smooth@load-auto": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-smooth@load-rt-transport": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt"]},
    "ras-thin-rough@load-raster": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-rough@load-auto": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@load-rt-transport": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-thin-rough", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt"]},
    "ras-blended-pane@load-raster": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-blended-pane@load-auto": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-blended-pane@load-rt-transport": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-blended-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt"]},
    "ras-budget-pane@load-raster": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-budget-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
    "ras-budget-pane@load-auto": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-budget-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto", "--resolution", "1920x1080"]},
    "ras-budget-pane@load-rt-transport": {"gate": None, "kind": "support", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-budget-pane", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "rt", "--rt", "on", "--reflections", "rt", "--resolution", "1920x1080"]},
    "ras-thin-smooth@model": {"gate": "RAS-1", "kind": "ras1-model", "owner": "25b", "threshold": "ras1", "controls": [], "scene": "ras-thin-smooth", "gated": False, "needs": ["ras-thin-smooth@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-rough@model": {"gate": "RAS-1", "kind": "ras1-model", "owner": "26", "threshold": "ras1", "controls": ["lod-zero"], "scene": "ras-thin-rough", "gated": True, "needs": ["ras-thin-rough@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-blended-pane@model": {"gate": "RAS-1", "kind": "ras1-model", "owner": "26", "threshold": "ras1", "controls": ["lod-zero", "coverage-ignored"], "scene": "ras-blended-pane", "gated": True, "needs": ["ras-blended-pane@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-smooth@physics-mitsuba": {"gate": "RAS-2", "kind": "ras2-mitsuba", "owner": "26", "threshold": "ras2", "controls": ["transmission-not-tinted"], "scene": "ras-thin-smooth", "gated": True, "needs": ["ras-thin-smooth@f15-rt-seed1"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-smooth@physics-rt": {"gate": "RAS-2", "kind": "ras2-rt", "owner": "26", "threshold": "ras2", "controls": ["transmission-not-tinted"], "scene": "ras-thin-smooth", "gated": True, "needs": ["ras-thin-smooth@f15-rt-seed1", "ras-thin-smooth@f15-rt-seed2", "ras-thin-smooth/untinted=1@f15-rt-seed1"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
    "ras-thin-smooth@declared-residual": {"gate": None, "kind": "ras-residual", "owner": "25b", "threshold": "ras1", "controls": [], "scene": "ras-thin-smooth", "gated": False, "needs": ["ras-thin-smooth@declared-residual-fast", "ras-thin-smooth@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-thin-rough@declared-residual": {"gate": None, "kind": "ras-residual", "owner": "25b", "threshold": "ras1", "controls": [], "scene": "ras-thin-rough", "gated": False, "needs": ["ras-thin-rough@declared-residual-fast", "ras-thin-rough@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]},
    "ras-budget-pane/bg=1@absence": {"gate": None, "kind": "ras-bg-absence", "owner": "25b", "threshold": None, "controls": [], "scene": "ras-budget-pane/bg=1", "gated": True, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--resolution", "1920x1080"]},
}
# f16-keys end

ACTIVATES = ["pending:RAS-1:25b", "ras-thin-smooth@model", "ras-thin-smooth@declared-residual", "ras-thin-rough@declared-residual",
             "ras-budget-pane/bg=1@absence"]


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
    except ImportError as error:
        raise RuntimeError(f"the raster kinds need numpy, tools/f16_reference.py and tools/f16_raster_compare.py ({error}); "
                           f"run the runner as: {UV_COMMAND}") from error
    return np, ref, compare


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _load(ref, folder, name, others):
    """({other: image}, None) or (None, the failing result) when a sibling capture is missing."""
    images = {}
    for other in others:
        path = sibling(folder, name, other) / "engine.pfm"
        if not path.is_file():
            return None, {"pass": False, "reason": f"missing {path}: select {other}", "controls": {}}
        images[other] = ref.read_pfm(path)
    return images, None


def _stub(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def ras1_model(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras2_mitsuba(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras2_rt(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras_residual(context, name, spec, folder):
    return _stub(context, name, spec, folder)


def ras_bg_absence(context, name, spec, folder):
    return _stub(context, name, spec, folder)


KINDS = {"ras1-model": ras1_model, "ras2-mitsuba": ras2_mitsuba, "ras2-rt": ras2_rt, "ras-residual": ras_residual,
         "ras-bg-absence": ras_bg_absence}
