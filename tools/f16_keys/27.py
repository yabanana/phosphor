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
  ras-grazing-report  report-only (the grazing-angle glass case of the F16.2 plan, review finding F-m18..21): `ras-thin-smooth/grazing=1`, the
                  four thin panes of ticket 25b's rig each yawed about its own Y axis to about 80 degrees of incidence.  It asserts only
                  correctness invariants (a valid capture, the four panes routed, an opaque colour pyramid, finite and non-negative pixels, a
                  non-empty ROI per pane) and publishes per pane the Rec. 709 luminance mean and p99, the panes' yaw and incidence, two 8-bit
                  sRGB images, the routing count, the lighting flags and, when the declared-model reference can run on the `@opaque` support
                  capture (need 0), its render and its per-pane error (published, never asserted; no decision-12 threshold is involved).  The
                  pane map is built from the capture's own snapshot (the turned panes do not project onto tools/f16_raster_compare.py's
                  screen rectangles), not typed.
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
# The negative control of RAS-3 (decision 12): every attenuation distance scaled by this factor in the closed form.
CONTROL_SCALES = {"attenuation-distance-doubled": 2.0}
# scene.json of a snapshot (src/renderer/offline_reference.cpp:239-240): a material's GPU `flags` (MATERIAL_FLAG_DOUBLE_SIDED = 1u << 0,
# src/renderer/gpu_types.h:60) and its `feature_bits` (MATERIAL_FEATURE_TRANSMISSION 1u << 5 | MATERIAL_FEATURE_VOLUME 1u << 6, :96-97).
MATERIAL_FLAG_DOUBLE_SIDED = 1
VOLUME_BITS = 96
# The grazing-angle glass case (`ras-thin-smooth/grazing=1`, report-only): the rig's four panes (TransparencyValidation::RasterThinSmooth,
# tools/f16_raster_compare.py PANES), each yawed about its own Y axis by +-RasterGrazingYawDegrees (src/testbench/transparency_validation.h),
# so the camera (0, 1, 4) meets every pane plane at about 80 degrees of incidence (the plain rig: 12.9 degrees).
GRAZING_RIG = "ras-thin-smooth"
GRAZING_ROUTED = 4                 # the four panes: transparency.raster_transport_instances
GRAZING_MIN_INCIDENCE = 60.0       # degrees: below it the /grazing=1 field did not take effect (a sanity bound of the capture, not a gate)
GRAZING_CENTRE_TOLERANCE = 1e-3    # m: a snapshot instance is pane k when its world translation is within this of the pane centre
UNIT_QUAD_HALF = 0.5               # src/testbench/transparency_validation.cpp:1107 unitQuad(): the corners (+-0.5, +-0.5, 0) of the panes' mesh
MATERIAL_FEATURE_TRANSMISSION = 32  # 1u << 5 of the `feature_bits` of scene.json materials (src/renderer/gpu_types.h:96)
# report.lighting fields published by the grazing report (src/diagnostics/bench_report.cpp:190-210): the flags the capture ran with
GRAZING_LIGHTING_FIELDS = ("shadows", "direct", "gi", "reflections", "ao", "denoise_requested", "denoise_effective", "denoise_fallback",
                           "atmosphere", "fog", "clouds", "fog_homogeneous", "sun_index", "volume_oracle")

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
    "ras-thin-smooth/grazing=1@opaque": {"gate": None, "kind": "support", "owner": "27", "threshold": None, "controls": [], "scene": "ras-thin-smooth/grazing=1", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-thin-smooth/grazing=1@report": {"gate": None, "kind": "ras-grazing-report", "owner": "27", "threshold": None, "controls": [], "scene": "ras-thin-smooth/grazing=1", "gated": False, "needs": ["ras-thin-smooth/grazing=1@opaque"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
}
# f16-keys end

# The two placeholders this ticket retires (RAS-1 stays pending on tickets 27b and 28), then the eight judged keys of this module and the
# report-only grazing key (the six support captures need no activation).
ACTIVATES = ["pending:RAS-1:27", "pending:RAS-3:27", "ras-volume-slab@model", "ras-volume-slab@rt", "ras-volume-slab@mirrored",
             "ras-volume-slab/double-sided=1", "ras-volume-slab@async", "ras-volume-slab@transients", "ras-volume-slab@fog", "ras-absorption",
             "ras-thin-smooth/grazing=1@report"]


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/25b.py."""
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
        raise RuntimeError(f"the raster volume kinds need numpy, tools/f16_reference.py and tools/f16_raster_compare.py ({error}); "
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


def _inputs(ref, name, spec, folder, needs):
    """(problem, data): the own capture, snapshot and report of `folder`, the thresholds and the images of `needs` (in order)."""
    folder = pathlib.Path(folder)
    for path in (folder / "engine.pfm", folder / "snapshot"):
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {name}", "controls": {}}, None
    images, problem = _load(ref, folder, name, needs)
    if problem:
        return problem, None
    report_path = folder / "report.json"
    if not report_path.is_file():
        return {"pass": False, "reason": f"missing {report_path}: select {name}", "controls": {}}, None
    thresholds = ref.load_thresholds()
    data = {"candidate": ref.read_pfm(folder / "engine.pfm"), "snapshot": folder / "snapshot", "thresholds": thresholds,
            "report": json.loads(report_path.read_text()), "images": [images[need] for need in needs],
            "paths": [sibling(folder, name, need) / "engine.pfm" for need in needs], "rig": spec["scene"].split("/")[0]}
    if spec["threshold"]:
        data["gate"] = thresholds["gates"][spec["threshold"]]
    return None, data


def _missing(folder, name, wants):
    """The failing result for the first of `wants` ((key name, path relative to that key's folder); the key `name` is the own folder) that
    does not exist, else None: "missing <path>: select <key>"."""
    folder = pathlib.Path(folder)
    for key, relative in wants:
        path = (folder if key == name else sibling(folder, name, key)) / relative
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {key}", "controls": {}}
    return None


def _line(name, m, dropped, misses, suffix=""):
    print(f"{name}: mask {m['mask_pixels']} band {m['band_pixels']} roi {m['roi_pixels']} kept {m['kept_fraction']:.4f} "
          f"dropped {dropped} misses {misses}{suffix}")


def _flags(path):
    """The GPU instance words of a snapshot's scene.json (`instances[].flags`, src/renderer/offline_reference.cpp:250-254), as 26.py."""
    return [int(instance["flags"]) for instance in json.loads(pathlib.Path(path).read_text())["instances"]]


def _volume_flags(path):
    """The GPU `flags` of the volume materials of a snapshot's scene.json, in material-index order: the `materials` entries whose
    `feature_bits` hold TRANSMISSION | VOLUME (src/renderer/offline_reference.cpp:239-240)."""
    materials = json.loads(pathlib.Path(path).read_text())["materials"]
    return [int(material["flags"]) for material in materials if (int(material["feature_bits"]) & VOLUME_BITS) == VOLUME_BITS]


def _differing(np, a, b):
    """Pixels whose float32 bit patterns differ in any channel (the rule of tools/f16_raster_layers.py differing_pixels); ValueError on a
    shape mismatch."""
    a, b = np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"image sizes differ: {a.shape} against {b.shape}")
    return int((a.view(np.uint32) != b.view(np.uint32)).any(axis=-1).sum())


def absorption_map(np, compare, width, height):
    """int32 (height, width): k where the pixel-centre ray meets the front-face plane z = ABSORPTION_FRONT_Z inside slab k (the front
    faces of the six slabs, ticket 27 RB9: the side faces project outside them), -1 elsewhere."""
    dx, dy = compare.view_rays(width, height)
    distance = compare.CAMERA_Z - ABSORPTION_FRONT_Z
    x, y = distance * dx, compare.CAMERA_Y + distance * dy
    out = np.full((height, width), -1, dtype=np.int32)
    for k, (cx, cy) in enumerate(ABSORPTION_PANES):
        inside = (np.abs(x - cx) <= ABSORPTION_HALF) & (np.abs(y - cy) <= ABSORPTION_HALF)
        out[inside & (out < 0)] = k
    return out


def halves_map(np, width, height):
    """int32 (height, width): 0 in the columns left of the centre column, 1 from it on (slab 0 is left of the centre, slab 1 right of it:
    centres at columns 523 and 757 at 1280 x 720, ticket 27 RB3)."""
    out = np.zeros((height, width), dtype=np.int32)
    out[:, width // 2:] = 1
    return out


def ras1_volume(context, name, spec, folder):
    """RAS-1 on a volume rig: the engine's hdr capture against the raster reference fed with the opaque capture of the same run (need 0).
    Routing is the rig's slab count (VOLUME_RIGS), backdrop coverage the narrow checker's, the statistics are split per slab at the centre
    column.  `@mirrored` (the key's name ends in it) adds the mirrored-instance evidence to `pass` and REPORTS the identity against the
    unmirrored capture (need 1), never gated (ticket 27 RB5)."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec.get("needs", [])
        problem, data = _inputs(ref, name, spec, folder, needs)
        if problem:
            return _finish(folder, problem)
        thresholds, g, candidate, rig = data["thresholds"], data["gate"], data["candidate"], data["rig"]
        expected = VOLUME_RIGS[rig]  # a rig outside VOLUME_RIGS is a KeyError: an invalid run
        mirrored = name.rsplit("@", 1)[-1] == "mirrored"
        main = compare.raster_reference(data["snapshot"], data["paths"][0], folder / "reference")
        m, e = compare.ras_metric(candidate, main["image"], main["roi"], main["mask"], thresholds)
        height, width = candidate.shape[:2]
        misses = compare.backdrop_misses(main["roi"], "narrow")
        routed = data["report"]["transparency"]["raster_transport_instances"]
        routing_ok = routed == expected
        reasons = []
        result = {"pass": False, **m, "dropped_pixels": main["report"]["dropped_pixels"],
                  "unrefracted_pixels": main["report"].get("unrefracted_pixels", 0), "backdrop_misses": misses,
                  "raster_transport_instances": routed, "routing": "ok" if routing_ok else "mismatch",
                  "per_slab": compare.per_pane(e, main["roi"], halves_map(np, width, height))}
        passed = (not m["void"]) and misses == 0 and routing_ok and m["mean"] <= g["mean"] and m["p99"] <= g["p99"]
        if m["void"]:
            reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
        if misses:
            reasons.append(f"{misses} ROI pixels see no backdrop")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        if m["mean"] > g["mean"] or m["p99"] > g["p99"]:
            reasons.append(f"RAS-1: mean {m['mean']:.6f} (gate {g['mean']}), p99 {m['p99']:.6f} (gate {g['p99']})")
        controls = {}
        for control in spec["controls"]:
            r = compare.raster_reference(data["snapshot"], data["paths"][0], folder / f"control-{control}", control)
            cm, _ = compare.ras_metric(candidate, r["image"], main["roi"], main["mask"], thresholds)
            controls[control] = {"fails_gate": bool(cm["mean"] > g["mean"] or cm["p99"] > g["p99"]), "mean": cm["mean"], "p99": cm["p99"]}
        suffix = ""
        if mirrored:
            unmirrored = needs[1]
            problem = _missing(folder, name, [(name, "snapshot/scene.json"), (unmirrored, "snapshot/scene.json")])
            if problem:
                return _finish(folder, problem)
            own = sum(1 for flags in _flags(folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
            plain = sum(1 for flags in _flags(sibling(folder, name, unmirrored) / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
            evidence = {"mirrored_instances": own, "unmirrored_capture_mirrored_instances": plain, "ok": own == 1 and plain == 0}
            if not evidence["ok"]:
                reasons.append(f"mirrored instances: {own} in {name} (expected 1) and {plain} in {unmirrored} (expected 0)")
            passed = passed and evidence["ok"]
            equal = (folder / "engine.pfm").read_bytes() == data["paths"][1].read_bytes()
            differing = _differing(np, candidate, data["images"][1])
            result["evidence"] = evidence
            result["identity"] = {"of": unmirrored, "gated": False, "equal": bool(equal), "differing_pixels": differing,
                                  "note": "not gated: the mirrored cube's face diagonals flip (src/scene/procedural.cpp:188-200), so the "
                                          "interpolated worldPos may differ by an ulp and move the volume exit sample (27 correctness review, "
                                          "finding 1)"}
            suffix = f" identity {bool(equal)} {differing}"
        result["pass"] = bool(passed)
        result["controls"] = controls
        if not passed:
            result["reason"] = "; ".join(reasons) if reasons else "RAS-1 not met"
        _line(name, m, main["report"]["dropped_pixels"], misses, suffix)
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras1-volume: invalid run: {type(error).__name__}: {error}") from error


def ras_double_sided(context, name, spec, folder):
    """`ras-volume-slab/double-sided=1` against `ras-volume-slab@model` (need 0) at 0 ULP (stronger than the ticket's 0 px, RB7), with the
    evidence that the field took effect: slab 0's material (the volume material of lower index) is double-sided in the own snapshot, slab 1's
    is not, and neither is in need 0's snapshot."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        need = spec.get("needs", [])[0]
        problem = _missing(folder, name, [(name, "engine.pfm"), (need, "engine.pfm"), (name, "snapshot/scene.json"), (need, "snapshot/scene.json")])
        if problem:
            return _finish(folder, problem)
        need_folder = sibling(folder, name, need)
        a_path, b_path = folder / "engine.pfm", need_folder / "engine.pfm"
        equal = a_path.read_bytes() == b_path.read_bytes()
        a, b = ref.read_pfm(a_path), ref.read_pfm(b_path)
        differing = _differing(np, a, b)
        max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        own = [bool(flags & MATERIAL_FLAG_DOUBLE_SIDED) for flags in _volume_flags(folder / "snapshot" / "scene.json")]
        other = [bool(flags & MATERIAL_FLAG_DOUBLE_SIDED) for flags in _volume_flags(need_folder / "snapshot" / "scene.json")]
        evidence = {"own_volume_materials_double_sided": own, "need_volume_materials_double_sided": other,
                    "ok": own == [True, False] and other == [False, False]}
        passed = bool(equal and evidence["ok"])
        result = {"pass": passed, "equal": bool(equal), "differing_pixels": differing, "max_abs": max_abs, "of": need, "evidence": evidence,
                  "controls": {}}
        reasons = []
        if not equal:
            reasons.append(f"{differing} pixels differ from {need} (max {max_abs:.6g}): the double-sided identity of ticket 27 is broken")
        if not evidence["ok"]:
            reasons.append(f"the double-sided field did not take effect: the volume materials' double-sided flags are {own} in {name} "
                           f"(expected [True, False]) and {other} in {need} (expected [False, False])")
        if reasons:
            result["reason"] = "; ".join(reasons)
        print(f"{name}: equal {bool(equal)} differing {differing} max {max_abs:.6g}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras-double-sided: invalid run: {type(error).__name__}: {error}") from error


def _factors(np, scale):
    """The closed-form transmittance per slab k: colour^(ABSORPTION_PATH / (distance x scale)) per channel (the ticket's `c^(x/d)`)."""
    return [np.array(ABSORPTION_COLOURS[k // 3], dtype=np.float64) ** (ABSORPTION_PATH / (ABSORPTION_DISTANCES[k % 3] * scale))
            for k in range(len(ABSORPTION_PANES))]


def ras3_absorption(context, name, spec, folder):
    """RAS-3: the engine's `ras-absorption` capture A against the closed form b = C x c^(0.1 / d) per pane, C = the `/clear=1` capture (need
    0, attenuation distance +inf: the reflection and weight terms are equal in both runs, so the ratio is the absorption alone), on the
    analytic front-face map eroded by two pixels; decision 12's `e` on luminance, per-pane mean, gate = the worst pane."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec.get("needs", [])
        problem, data = _inputs(ref, name, spec, folder, needs)
        if problem:
            return _finish(folder, problem)
        thresholds, g, a, rig = data["thresholds"], data["gate"], data["candidate"], data["rig"]
        expected = VOLUME_RIGS[rig]
        clear = data["images"][0].astype(np.float64)
        height, width = a.shape[:2]
        pmap = absorption_map(np, compare, width, height)
        roi, mask = compare.erode_same(pmap), pmap >= 0
        roi_pixels = int(roi.sum())
        kept = roi_pixels / int(mask.sum()) if mask.sum() else 0.0
        void = bool(kept < thresholds["common"]["roi_min_fraction"])
        floor_fraction = thresholds["common"]["floor_fraction"]
        gate = g["mean_per_pane"]

        def closed_form(scale):
            """(worst per-pane mean, the per-pane statistics) of `a` against C x factors(scale)."""
            b = clear.copy()
            for k, factor in enumerate(_factors(np, scale)):
                b[pmap == k] = clear[pmap == k] * factor
            e, _ = ref.relative_error(a, b, roi, floor_fraction)
            panes = compare.per_pane(e, roi, pmap)
            return max(p["mean"] for p in panes), panes

        worst, panes = closed_form(1.0)
        a64 = a.astype(np.float64)
        for k, factor in enumerate(_factors(np, 1.0)):  # published next to each pane: the measured ratio mean(A / C) and the typed factor
            pick = roi & (pmap == k)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (a64[pick] / clear[pick]).mean(axis=0).tolist() if pick.any() else [float("nan")] * 3
            panes[k]["ratio"], panes[k]["factor"] = ratio, factor.tolist()
        routed = data["report"]["transparency"]["raster_transport_instances"]
        routing_ok = routed == expected
        controls = {}
        for control in spec["controls"]:
            scale = CONTROL_SCALES[control]  # an unknown control is a KeyError: an invalid run
            control_worst, control_panes = closed_form(scale)
            controls[control] = {"fails_gate": bool(control_worst > gate), "worst": control_worst,
                                 "per_pane": [{"pane": p["pane"], "pixels": p["pixels"], "mean": p["mean"]} for p in control_panes]}
        passed = (not void) and routing_ok and worst <= gate
        reasons = []
        if void:
            reasons.append(f"the ROI keeps {kept:.4f} of the mask (void)")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        reasons.extend(f"RAS-3: pane {p['pane']} mean {p['mean']:.6f} (gate {gate})" for p in panes if p["mean"] > gate)
        result = {"pass": bool(passed), "void": void, "kept_fraction": kept, "roi_pixels": roi_pixels, "mask_pixels": int(mask.sum()),
                  "worst": worst, "gate": gate, "raster_transport_instances": routed, "routing": "ok" if routing_ok else "mismatch",
                  "per_pane": panes, "controls": controls}
        if not passed:
            result["reason"] = "; ".join(reasons) if reasons else "RAS-3 not met"
        print(f"{name}: roi {roi_pixels} kept {kept:.4f} worst {worst:.6f}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras3-absorption: invalid run: {type(error).__name__}: {error}") from error


def ras_fog_report(context, name, spec, folder):
    """Report-only (the ticket's S12): the fogged volume rig (own capture F) beside the unfogged `ras-volume-slab@model` capture M (need 0).
    ROI = need 0's `reference/roi.pfm` (written by its ras1-volume evaluation; missing: only the finiteness checks).  Published: finite, no
    negative channel, and per half (the two slabs) the mean and p99 of F's and M's luminance over the ROI.  No reference comparison."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        need = spec.get("needs", [])[0]
        problem = _missing(folder, name, [(name, "engine.pfm"), (need, "engine.pfm")])
        if problem:
            return _finish(folder, problem)
        model_folder = sibling(folder, name, need)
        fog, model = ref.read_pfm(folder / "engine.pfm"), ref.read_pfm(model_folder / "engine.pfm")
        if fog.shape != model.shape:
            raise ValueError(f"the fogged capture is {fog.shape}, the unfogged one {model.shape}")
        finite_pixels = np.isfinite(fog).all(axis=-1)
        nonfinite = int((~finite_pixels).sum())
        negative = int((finite_pixels & (np.nan_to_num(fog) < 0.0).any(axis=-1)).sum())
        finite, non_negative = nonfinite == 0, negative == 0
        result = {"pass": bool(finite and non_negative), "report_only": True, "finite": finite, "non_negative": non_negative,
                  "nonfinite_pixels": nonfinite, "negative_pixels": negative, "controls": {}}
        reasons = []
        if nonfinite:
            reasons.append(f"{nonfinite} non-finite pixels")
        if negative:
            reasons.append(f"{negative} negative pixels")
        roi_path = model_folder / "reference" / "roi.pfm"
        if roi_path.is_file():
            roi = ref.read_pfm(roi_path)[..., 0] > 0.5
            height, width = fog.shape[:2]
            halves = halves_map(np, width, height)
            luma = np.asarray(ref.LUMA, dtype=np.float64)
            fog_y = np.nan_to_num(fog.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
            model_y = np.nan_to_num(model.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
            result["roi"] = {"pixels": int(roi.sum())}
            result["per_half"] = [{"half": h, "pixels": f["pixels"], "fog": {"mean": f["mean"], "p99": f["p99"]},
                                   "model": {"mean": u["mean"], "p99": u["p99"]}}
                                  for h, (f, u) in enumerate(zip(compare.per_pane(fog_y[roi], roi, halves),
                                                                 compare.per_pane(model_y[roi], roi, halves)))]
            roi_text = str(int(roi.sum()))
        else:
            result["roi"] = "not available"
            roi_text = "not available"
        if reasons:
            result["reason"] = "; ".join(reasons)
        print(f"{name}: finite {finite} non_negative {non_negative} roi {roi_text}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras-fog-report: invalid run: {type(error).__name__}: {error}") from error


def _srgb8(np, image):
    """(H, W, 3) uint8: the sRGB encoding of the linear image clamped to [0, 1] (non-finite values as 0), as tools/f16_keys/26b.py."""
    x = np.clip(np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.round(s * 255.0).astype(np.uint8)


def _write_ppm(path, pixels):
    """A binary P6 PPM of (H, W, 3) uint8 pixels, rows top first."""
    height, width = pixels.shape[:2]
    pathlib.Path(path).write_bytes(f"P6\n{width} {height}\n255\n".encode() + pixels.tobytes())


def _environment(folder):
    """The exported snapshot's declared environment (`sky`) and lights, or "not available" (as tools/f16_keys/26b.py)."""
    try:
        data = json.loads((pathlib.Path(folder) / "snapshot" / "scene.json").read_text())
        return {"sky": data["sky"], "lights": [{k: light.get(k) for k in ("type", "direction", "color", "intensity")} for light in data["lights"]]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "not available"


def _fallback_draws(text):
    """Fallback draws of the last pipeline summary line of an engine log (None without one): tools/f16_check.py fallback_draws."""
    tools = str(pathlib.Path(__file__).resolve().parents[1])
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_check
    return f16_check.fallback_draws(text)


def pane_geometry(np, data, centres):
    """([{"pane": k, "world": (4, 4) float64, "yaw_degrees", "incidence_degrees"} or None for each of `centres`], [problems]) from the
    parsed scene.json `data` of a snapshot.  A pane is the instance whose material holds the transmission feature and whose world
    translation is within GRAZING_CENTRE_TOLERANCE of the pane centre (a yaw about the pane's own Y axis keeps it); the yaw is the angle of
    the pane's world normal (the mesh's +Z) about Y, the incidence the angle between that normal and the direction to the camera
    (0 = face-on, 90 = edge-on; the normal's sign does not matter, a mirrored pane flips it)."""
    camera = np.asarray(data["camera"]["position"], dtype=np.float64)
    materials = data["materials"]
    glass = [instance for instance in data["instances"] if int(materials[instance["material"]].get("feature_bits", 0)) & MATERIAL_FEATURE_TRANSMISSION]
    panes, problems = [], []
    for k, (cx, cy, *_size) in enumerate(centres):  # compare.PANES rows are (centre x, centre y, width, height)
        found = None
        for instance in glass:
            world = np.asarray(instance["world"], dtype=np.float64).reshape(4, 4, order="F")
            if np.max(np.abs(world[:3, 3] - np.array([cx, cy, 0.0]))) <= GRAZING_CENTRE_TOLERANCE:
                found = world
                break
        if found is None:
            panes.append(None)
            problems.append(f"pane {k} (centre {cx}, {cy}, 0) is not a transmissive instance of the snapshot")
            continue
        normal = found[:3, :3] @ np.array([0.0, 0.0, 1.0])
        normal = normal / np.linalg.norm(normal)
        to_camera = camera - found[:3, 3]
        to_camera = to_camera / np.linalg.norm(to_camera)
        panes.append({"pane": k, "world": found, "yaw_degrees": float(np.degrees(np.arctan2(normal[0], normal[2]))),
                      "incidence_degrees": float(np.degrees(np.arccos(min(1.0, abs(float(normal @ to_camera))))))})
    return panes, problems


def grazing_pane_map(np, data, panes):
    """int32 (height, width): k where the pixel-centre ray of the snapshot's camera first meets the unit quad of pane k (the instance world
    matrices of `pane_geometry`: the ray taken into the quad's local space, local z = 0, |x|, |y| <= UNIT_QUAD_HALF), -1 elsewhere.  The
    camera, the rays and the pixel convention are those of tools/f16_raster_reference.py (Camera.rays_at)."""
    c = data["camera"]
    width, height = int(c["width"]), int(c["height"])
    position = np.asarray(c["position"], dtype=np.float64)
    forward = np.asarray(c["direction"], dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(c["up"], dtype=np.float64))
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    scale = height / (2.0 * np.tan(float(c["fov_y_radians"]) / 2.0))
    x = (np.arange(width) + 0.5 - width / 2.0) / scale
    y = (height / 2.0 - (np.arange(height) + 0.5)) / scale
    rays = forward[None, None, :] + right[None, None, :] * x[None, :, None] + up[None, None, :] * y[:, None, None]  # (H, W, 3), not unit
    out = np.full((height, width), -1, dtype=np.int32)
    nearest = np.full((height, width), np.inf)
    for pane in panes:
        if pane is None:
            continue
        inverse = np.linalg.inv(pane["world"])
        origin = inverse[:3, :3] @ position + inverse[:3, 3]
        local = rays @ inverse[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -origin[2] / local[..., 2]
            hit_x, hit_y = origin[0] + t * local[..., 0], origin[1] + t * local[..., 1]
        inside = np.isfinite(t) & (t > 0.0) & (np.abs(hit_x) <= UNIT_QUAD_HALF) & (np.abs(hit_y) <= UNIT_QUAD_HALF) & (t < nearest)
        out[inside] = pane["pane"]
        nearest[inside] = t[inside]
    return out


def _pane_rows(np, compare, values, roi, panes, count):
    """One {"pane", "pixels", "mean", "p99"} per pane k < count of `values` (an (H, W) array) over the ROI pixels of that pane (zeros for a
    pane without ROI pixels: the validity check reports it)."""
    rows = {row["pane"]: row for row in compare.per_pane(np.asarray(values)[roi], roi, panes)}
    return [{"pane": k, "pixels": rows[k]["pixels"] if k in rows else 0, "mean": rows[k]["mean"] if k in rows else 0.0,
             "p99": rows[k]["p99"] if k in rows else 0.0} for k in range(count)]


def ras_grazing_report(context, name, spec, folder):
    """Report-only (the grazing-angle glass case of the F16.2 plan): `ras-thin-smooth/grazing=1`, the four panes yawed to about 80 degrees
    of incidence.  The pane map is NOT the screen rectangles of tools/f16_raster_compare.py (the turned panes project elsewhere): it is
    built from the capture's own snapshot (scene.json: the camera and the four transmissive instances' world matrices, `grazing_pane_map`)
    and eroded as the raster keys do (`compare.erode_same`).  Published: per pane the Rec. 709 luminance mean and p99 over the ROI, the
    panes' yaw and incidence, two 8-bit sRGB images (the engine's and, when the declared-model reference can run on the opaque capture of
    need 0, its render), the routing count, the report's lighting flags and the snapshot's environment; and the declared-model error per pane
    (mean, p99 of decision 12's relative error), never asserted.  `pass` holds only correctness invariants: no fallback draw, the
    Transparency pass present, `GRAZING_ROUTED` raster-transport instances, an opaque colour pyramid, no non-finite and no negative pixel,
    the four panes found at their incidence (>= GRAZING_MIN_INCIDENCE) and a non-empty ROI on each.  NEVER raises."""
    folder = pathlib.Path(folder)
    try:
        np, ref, compare = _tools()
        need = spec["needs"][0]
        for path in (folder / "engine.pfm", folder / "report.json", folder / "snapshot" / "scene.json"):
            if not path.is_file():
                return _finish(folder, {"pass": False, "reason": f"missing {path}: select {name}", "controls": {}})
        engine = ref.read_pfm(folder / "engine.pfm")
        report = json.loads((folder / "report.json").read_text())
        data = json.loads((folder / "snapshot" / "scene.json").read_text())
        height, width = engine.shape[:2]
        reasons = []
        # --- the validity of the capture --------------------------------------------------------------------------------------------
        log = folder / "engine.log"
        draws = _fallback_draws(log.read_text(errors="replace")) if log.is_file() else None
        if draws is None or draws > 0:
            reasons.append(f"fallback draws {draws!r} (the capture must have none)")
        transparency = report.get("transparency") if isinstance(report.get("transparency"), dict) else {}
        lighting = report.get("lighting") if isinstance(report.get("lighting"), dict) else {}
        routed, pyramid = transparency.get("raster_transport_instances"), transparency.get("pyramid_bytes")
        if transparency.get("pass_present") is not True:
            reasons.append("report.transparency.pass_present is not true")
        if routed != GRAZING_ROUTED:
            reasons.append(f"raster_transport_instances {routed!r}, expected {GRAZING_ROUTED}")
        if type(pyramid) is not int or pyramid <= 0:
            reasons.append(f"report.transparency.pyramid_bytes is {pyramid!r}: the raster glass samples no opaque colour pyramid")
        finite = np.isfinite(engine).all(axis=-1)
        nonfinite = int((~finite).sum())
        negative = int((finite & (np.nan_to_num(engine) < 0.0).any(axis=-1)).sum())
        if nonfinite:
            reasons.append(f"{nonfinite} non-finite pixels")
        if negative:
            reasons.append(f"{negative} negative pixels (the composite clamps every row)")
        # --- the pane map of the capture itself ---------------------------------------------------------------------------------------
        panes_data, problems = pane_geometry(np, data, compare.PANES[GRAZING_RIG])
        reasons.extend(problems)
        if (int(data["camera"]["height"]), int(data["camera"]["width"])) != (height, width):
            raise ValueError(f"the snapshot's camera is {data['camera']['width']}x{data['camera']['height']}, the capture {width}x{height}")
        for pane in panes_data:
            if pane is not None and pane["incidence_degrees"] < GRAZING_MIN_INCIDENCE:
                reasons.append(f"pane {pane['pane']}: incidence {pane['incidence_degrees']:.2f} degrees, the /grazing=1 field did not take effect")
        pmap = grazing_pane_map(np, data, panes_data)
        roi = compare.erode_same(pmap)
        luma = np.asarray(ref.LUMA, dtype=np.float64)
        engine_y = np.nan_to_num(np.asarray(engine, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
        rows = _pane_rows(np, compare, engine_y, roi, pmap, len(compare.PANES[GRAZING_RIG]))
        for row in rows:
            row["mask_pixels"] = int((pmap == row["pane"]).sum())
            if row["pixels"] == 0:
                reasons.append(f"pane {row['pane']} has an empty ROI ({row['mask_pixels']} mask pixels)")
        per_pane = [{"pane": row["pane"], "mask_pixels": row["mask_pixels"], "pixels": row["pixels"], "engine": {"mean": row["mean"], "p99": row["p99"]},
                     **({} if panes_data[row["pane"]] is None else
                        {"yaw_degrees": panes_data[row["pane"]]["yaw_degrees"], "incidence_degrees": panes_data[row["pane"]]["incidence_degrees"]})}
                    for row in rows]
        _write_ppm(folder / "grazing-8bit.ppm", _srgb8(np, engine))
        images = {"hdr": str(folder / "engine.pfm"), "srgb8": str(folder / "grazing-8bit.ppm")}
        # --- the declared model (published, never asserted) -----------------------------------------------------------------------------
        declared = {"available": False, "reason": "not run"}
        opaque = sibling(folder, name, need) / "engine.pfm"
        try:
            if not opaque.is_file():
                raise FileNotFoundError(f"missing {opaque}: select {need}")
            thresholds = ref.load_thresholds()
            main = compare.raster_reference(folder / "snapshot", opaque, folder / "reference")
            metric, relative = compare.ras_metric(engine, main["image"], main["roi"], main["mask"], thresholds)
            model_y = np.nan_to_num(np.asarray(main["image"], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
            by_error = {row["pane"]: row for row in compare.per_pane(relative, main["roi"], pmap)}
            model_rows = _pane_rows(np, compare, model_y, main["roi"], pmap, len(rows))
            for row, model_row in zip(per_pane, model_rows):
                row["model"] = {"mean": model_row["mean"], "p99": model_row["p99"], "pixels": model_row["pixels"]}
                found = by_error.get(row["pane"])
                row["error"] = {"mean": found["mean"], "p99": found["p99"], "pixels": found["pixels"]} if found else "not available"
            _write_ppm(folder / "model-8bit.ppm", _srgb8(np, main["image"]))
            images.update({"model_hdr": str(folder / "reference" / "render.pfm"), "model_srgb8": str(folder / "model-8bit.ppm")})
            declared = {"available": True, "pooled": metric, "dropped_pixels": main["report"].get("dropped_pixels"),
                        "unrefracted_pixels": main["report"].get("unrefracted_pixels", 0),
                        "mask_difference_pixels": int(((pmap >= 0) != np.asarray(main["mask"], dtype=bool)).sum())}
        except (Exception, SystemExit) as failure:  # noqa: BLE001 - the model is optional: its failure is published, not an invalid run
            declared = {"available": False, "reason": f"{type(failure).__name__}: {failure}"}
        result = {"pass": not reasons, "report_only": True, "per_pane": per_pane, "roi_pixels": int(roi.sum()), "mask_pixels": int((pmap >= 0).sum()),
                  "nonfinite_pixels": nonfinite, "negative_pixels": negative, "raster_transport_instances": routed,
                  "pass_present": transparency.get("pass_present"), "pyramid_bytes": pyramid, "fallback_draws": draws,
                  "lighting": {k: lighting.get(k) for k in GRAZING_LIGHTING_FIELDS}, "environment": _environment(folder),
                  "declared_model": declared, "images": images, "controls": {}}
        if reasons:
            result["reason"] = "; ".join(reasons)
        means = " ".join(f"{row['engine']['mean']:.6f}/{row['engine']['p99']:.6f}" for row in per_pane)
        incidence = " ".join(f"{row['incidence_degrees']:.1f}" for row in per_pane if "incidence_degrees" in row)
        print(f"{name}: roi {int(roi.sum())} nonfinite {nonfinite} negative {negative} routed {routed} incidence {incidence} "
              f"luminance mean/p99 {means} declared model {'yes' if declared['available'] else 'no'}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - every failure after the inputs exist is an invalid run, never an exception
        return {"pass": False, "invalid": True, "reason": f"invalid run: {type(error).__name__}: {error}", "controls": {}}


KINDS = {"ras1-volume": ras1_volume, "ras-double-sided": ras_double_sided, "ras3-absorption": ras3_absorption, "ras-fog-report": ras_fog_report,
         "ras-grazing-report": ras_grazing_report}
