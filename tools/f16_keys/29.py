"""F16 ticket 29 (brief 29a1): the runner side of dispersion on the raster transport -- RAS-6 on the rig `ras-dispersion` (one pyramid tap
per colour channel, `tools/f16_raster_reference.py render --dispersion`, frozen control `single-ior`), its variants, the RT / probes identity
keys (the parameter is ignored there), the identity keys of the rig, the reported dispersive liquid row of ticket 28 and the cost capture of
the budget glass made dispersive -- with the rigs of `TransparencyValidation::rasterDispersionScenarios()`
(src/testbench/transparency_validation.{h,cpp}: ras-dispersion, ras-budget-pane/thickness=0.05/dispersion=1,
ras-liquid-flat-bed/dispersion=20).

Kinds (evaluated over the captures of the key's folder and of its needs, which sit next to it):
  ras6-dispersion        RAS-6: the engine's own `hdr` capture against `tools/f16_raster_reference.py render --dispersion` (one pyramid tap per
                         colour channel) fed with the `opaque` capture of the same run, the decision-12 error taken per colour channel (maximum
                         over RGB) over the glass mask minus a 2-pixel band; routing (`DISPERSION_RIG`), backdrop coverage and per-slab statistics;
                         its control `single-ior` (the three taps collapse onto the green one) must fail the gate.  The two rows of
                         tools/f16_keys/04.py (`ras-dispersion@model`, `@overflow`, scene None, RB11) read their captures by name
                         (`MODEL_CAPTURES`); `@overflow` is judged only in a `--variant overflow` run (not applicable under 26.py's
                         OVERFLOW_MODEL "scalar"), `@apple9` needs the forced family in both reports, `@mirrored` adds the mirrored-instance
                         evidence and REPORTS (never gates) the identity with the rig's capture.
  ras6-ignored           the RT transport (`@rt-transport`) and probes (`@probes`) ignore the parameter: byte identity of the capture of the
                         rig with its capture with dispersion 0 (need 0), with the evidence that the transport took effect and that the own
                         snapshot's two slab materials carry word 17 = 20.0 and 1.0 (need 0's: 0.0 and 0.0).
  ras4-liquid-dispersion report-only (directive R5): `tools/f16_raster_reference.py liquid --dispersion` against the dispersive liquid row's own
                         capture over the water ROI, the per-channel metric; `pass` stays True, the statistics are published.
`ras-identity` (`@async`, `@transients`) is registered by tools/f16_keys/26.py and evaluates the keys of this module as well.
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py, tools/f16_raster_compare.py and
tools/f16_raster_reference.py are imported inside the evaluators (an ImportError is a RuntimeError naming the command), and any other failure
after the argument checks is an invalid run (RuntimeError, verdict 3).  No number appears in KEYS; the thresholds come from
tools/f16_thresholds.json through f16_reference.
"""
import importlib.util
import json
import pathlib
import re
import struct
import sys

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
# The effective transmission transport (`transparency.transmission_effective`, src/diagnostics/bench_report.cpp:221) that each ignored-transport key
# must report in both of its captures, by the key's last `@` part.
TRANSPORTS = {"rt-transport": "rt", "probes": "probes"}
# The rig's two declared dispersions (TransparencyValidation::Dispersion0 / Dispersion1): word 17 of record 1 of its slab materials in material-index order.
RIG_DISPERSIONS = [20.0, 1.0]
# Routed instances / materials of the dispersive liquid row (`transparency.raster_transport_instances` / `_materials`,
# src/diagnostics/bench_report.cpp:235-236): the water.
LIQUID_ROUTED = 1
# scene.json of a snapshot (src/renderer/offline_reference.cpp:239-240): `feature_bits` TRANSMISSION 1u << 5 | VOLUME 1u << 6
# (src/renderer/gpu_types.h:96-97); the extension records are 20 words each, word 17 of record 1 is GPUMaterialExt1::dispersion
# (src/renderer/gpu_types.h:184, offset 68; src/renderer/material_extension_pack.cpp:91).
VOLUME_BITS = 96
DISPERSION_WORD = 17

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


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/27.py."""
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
        raise RuntimeError(f"the dispersion kinds need numpy, tools/f16_reference.py and tools/f16_raster_compare.py ({error}); "
                           f"run the runner as: {UV_COMMAND}") from error
    return np, ref, compare


def _keys_26():
    """26a1's module (its OVERFLOW_MODEL decides the overflow column), loaded by path as the registry loads every module (the pattern of
    tools/f16_keys/28.py:90-96)."""
    spec = importlib.util.spec_from_file_location("f16_keys_26_for_29", pathlib.Path(__file__).with_name("26.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _missing(folder, name, wants):
    """The failing result for the first of `wants` ((key name, path relative to that key's folder); the key `name` is the own folder) that
    does not exist, else None: "missing <path>: select <key>"."""
    folder = pathlib.Path(folder)
    for key, relative in wants:
        path = (folder if key == name else sibling(folder, name, key)) / relative
        if not path.exists():
            return {"pass": False, "reason": f"missing {path}: select {key}", "controls": {}}
    return None


def _field(report, *path):
    """The value at `path` of a nested report dict, None when any step is absent (the form of tools/f16_keys/26.py:135)."""
    value = report
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _flags(path):
    """The GPU instance words of a snapshot's scene.json (`instances[].flags`, src/renderer/offline_reference.cpp:250-254), as 27.py."""
    return [int(instance["flags"]) for instance in json.loads(pathlib.Path(path).read_text())["instances"]]


def _dispersion_words(path):
    """Word 17 of record 1 (`GPUMaterialExt1::dispersion`) of every volume material (feature bits TRANSMISSION | VOLUME) of a snapshot's
    scene.json, in material-index order, as floats (src/renderer/offline_reference.cpp:239-244 writes `feature_bits`, `extension_index` and the
    20-word records)."""
    data = json.loads(pathlib.Path(path).read_text())
    records = data["material_extensions"]["records"]
    words = []
    for material in data["materials"]:
        if (int(material["feature_bits"]) & VOLUME_BITS) == VOLUME_BITS:
            word = int(records[int(material["extension_index"]) + 1][DISPERSION_WORD])
            words.append(struct.unpack("<f", struct.pack("<I", word))[0])
    return words


def _differing(np, a, b):
    """Pixels whose float32 bit patterns differ in any channel (the rule of tools/f16_raster_layers.py differing_pixels); ValueError on a
    shape mismatch."""
    a, b = np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"image sizes differ: {a.shape} against {b.shape}")
    return int((a.view(np.uint32) != b.view(np.uint32)).any(axis=-1).sum())


def halves_map(np, width, height):
    """int32 (height, width): 0 in the columns left of the centre column, 1 from it on (slab 0 is left of the centre, slab 1 right of it:
    tools/f16_keys/27.py halves_map)."""
    out = np.zeros((height, width), dtype=np.int32)
    out[:, width // 2:] = 1
    return out


def ras6_metric(np, thresholds, candidate, reference, roi, mask):
    """(result, e): decision 12's relative error taken per colour channel, e_c = |a_c - b_c| / max(b_c, floor_fraction x mean_ROI(b_c), 1e-30),
    e = the maximum over the three channels, at every ROI pixel (the row-major order of `roi`'s True pixels).  `result`: the mask / band / ROI
    pixel counts, `kept_fraction` = roi.sum() / mask.sum(), `void` (kept below common.roi_min_fraction), the floors per channel and the
    statistics of `e` (tools/f16_raster_compare.py stats: mean, p95, p99, max).  `thresholds` holds `common.floor_fraction` and
    `common.roi_min_fraction` (tools/f16_reference.py load_thresholds())."""
    _, _, compare = _tools()
    roi, mask = np.asarray(roi, dtype=bool), np.asarray(mask, dtype=bool)
    a = np.asarray(candidate, dtype=np.float64)[roi]
    b = np.asarray(reference, dtype=np.float64)[roi]
    if b.shape[0]:
        floors = thresholds["common"]["floor_fraction"] * b.mean(axis=0)
        e = (np.abs(a - b) / np.maximum(np.maximum(b, floors), 1e-30)).max(axis=1)
    else:
        floors, e = np.zeros(3), np.zeros(0)
    kept = float(roi.sum()) / float(mask.sum()) if mask.sum() else 0.0
    result = {"mask_pixels": int(mask.sum()), "band_pixels": int((mask & ~roi).sum()), "roi_pixels": int(roi.sum()), "kept_fraction": kept,
              "void": bool(kept < thresholds["common"]["roi_min_fraction"]), "floor": [float(v) for v in floors], **compare.stats(e)}
    return result, e


def _reference(raster, ref, snapshot, out, opaque=None, control=None):
    """tools/f16_raster_reference.py in process with `--dispersion`: `render` over `snapshot` fed with the `opaque` capture, or, without
    `opaque`, `liquid` (the closed form reads no opaque capture); `control` names one of its controls.  A non-zero exit (a refusal) is an
    error naming its code.  Returns the image, mask, roi and report of `out`."""
    out = pathlib.Path(out)
    if opaque is None:
        argv = ["liquid", str(snapshot), "--specular-ms", "on", "--dispersion", "--out", str(out)]
    else:
        argv = ["render", str(snapshot), "--specular-ms", "on", "--dispersion", "--opaque", str(opaque), "--out", str(out)]
    if control:
        argv += ["--control", control]
    code = raster.main(argv)
    if code != 0:
        raise RuntimeError(f"f16_raster_reference {argv[0]} exit {code}")
    return {"image": ref.read_pfm(out / "render.pfm"), "mask": ref.read_pfm(out / "mask.pfm")[..., 0] > 0.5,
            "roi": ref.read_pfm(out / "roi.pfm")[..., 0] > 0.5, "report": json.loads((out / "report.json").read_text())}


def ras6_dispersion(context, name, spec, folder):
    """RAS-6: the engine's `hdr` capture of the rig against the per-channel raster reference fed with the `opaque` capture of the same run
    (the sibling captures of `MODEL_CAPTURES` for 04's two rows, the key's own folder and need 0 for the keys with a scene), the error taken per
    colour channel (maximum over RGB) over the glass mask minus a 2-pixel band, gated by `gates.ras6`; routing is the rig's two slabs
    (`DISPERSION_RIG`), backdrop coverage the narrow checker's.  The control `single-ior` is the same tool with the three taps collapsed onto
    the green one and must exceed the gate.  `@overflow` is judged only in a `--variant overflow` run (not applicable under 26.py's
    OVERFLOW_MODEL "scalar"), `@apple9` needs the forced family in both reports, `@mirrored` adds the mirrored-instance evidence and REPORTS
    the identity with the rig's capture (need 1), never gated (ticket 27 RB5)."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        variant = name.rsplit("@", 1)[-1]
        if variant == "overflow":
            if (context or {}).get("variant") != "overflow":
                return _finish(folder, {"pass": False, "controls": {},
                                        "reason": "a ...@overflow key is evaluated in a --variant overflow run (tools/f16_check.py --variant overflow)"})
            if _keys_26().OVERFLOW_MODEL == "scalar":
                print(f"{name}: not applicable (brief 26 F4 (ii))")
                return _finish(folder, {"pass": True, "report_only": True, "controls": {},
                                        "not_applicable": "26 F4 (ii): indexed dispersive fragments take the scalar row; RAS-6 is not judged on @overflow"})
        scene = spec["scene"]
        needs = spec.get("needs", [])
        own_key, opaque_key = (name, needs[0]) if scene is not None else MODEL_CAPTURES
        own_folder = folder if scene is not None else sibling(folder, name, own_key)
        opaque_folder = sibling(folder, name, opaque_key)
        wants = [(own_key, "engine.pfm"), (own_key, "report.json"), (own_key, "snapshot"), (opaque_key, "engine.pfm")]
        if variant == "apple9":
            wants.append((opaque_key, "report.json"))
        if variant == "mirrored":
            wants += [(name, "snapshot/scene.json"), (needs[1], "snapshot/scene.json"), (needs[1], "engine.pfm")]
        problem = _missing(folder, name, wants)
        if problem:
            return _finish(folder, problem)
        report = json.loads((own_folder / "report.json").read_text())
        evidence = None
        if variant == "apple9":
            # hardware.effective_capabilities (src/diagnostics/bench_report.cpp:354; tools/f16_check.py:495 reads it as lower case), as
            # tools/f16_keys/26.py:216-226.
            field = ("hardware", "effective_capabilities")
            values = [_field(report, *field), _field(json.loads((opaque_folder / "report.json").read_text()), *field)]
            evidence = {"field": ".".join(field), "own": values[0], "need": values[1]}
            if not all("apple9" in str(v).lower() for v in values):
                return _finish(folder, {"pass": False, "variant": variant, "evidence": evidence, "controls": {},
                                        "reason": f"the apple9 flag did not take effect: {'.'.join(field)} is {values[0]!r} in {own_key} "
                                                  f"and {values[1]!r} in {opaque_key}"})
        thresholds = ref.load_thresholds()
        g = thresholds["gates"][spec["threshold"]]
        candidate = ref.read_pfm(own_folder / "engine.pfm")
        import f16_raster_reference as raster
        opaque_path = opaque_folder / "engine.pfm"
        main = _reference(raster, ref, own_folder / "snapshot", folder / "reference", opaque_path)
        m, e = ras6_metric(np, thresholds, candidate, main["image"], main["roi"], main["mask"])
        height, width = candidate.shape[:2]
        misses = compare.backdrop_misses(main["roi"], "narrow")
        rig = (scene or MODEL_CAPTURES[0]).split("/")[0]
        expected = DISPERSION_RIG[rig]  # a rig outside DISPERSION_RIG is a KeyError: an invalid run
        routed = report["transparency"]["raster_transport_instances"]  # src/diagnostics/bench_report.cpp:236
        routing_ok = routed == expected
        reasons = []
        result = {"pass": False, **m, "dropped_pixels": main["report"].get("dropped_pixels", 0),
                  "unrefracted_pixels": main["report"].get("unrefracted_pixels", 0), "backdrop_misses": misses,
                  "raster_transport_instances": routed, "routing": "ok" if routing_ok else "mismatch",
                  "per_slab": compare.per_pane(e, main["roi"], halves_map(np, width, height))}
        passed = (not m["void"]) and routing_ok and misses == 0 and m["mean"] <= g["mean"] and m["p99"] <= g["p99"]
        if m["void"]:
            reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
        if misses:
            reasons.append(f"{misses} ROI pixels see no backdrop")
        if not routing_ok:
            reasons.append(f"raster_transport_instances {routed}, expected {expected}")
        if m["mean"] > g["mean"] or m["p99"] > g["p99"]:
            reasons.append(f"RAS-6: mean {m['mean']:.6f} (gate {g['mean']}), p99 {m['p99']:.6f} (gate {g['p99']})")
        controls = {}
        for control in spec["controls"]:
            r = _reference(raster, ref, own_folder / "snapshot", folder / f"control-{control}", opaque_path, control)
            cm, _ = ras6_metric(np, thresholds, candidate, r["image"], main["roi"], main["mask"])
            controls[control] = {"fails_gate": bool(cm["mean"] > g["mean"] or cm["p99"] > g["p99"]), "mean": cm["mean"], "p99": cm["p99"]}
        if evidence is not None:
            result["evidence"] = evidence
        if variant == "mirrored":
            unmirrored = needs[1]
            unmirrored_folder = sibling(folder, name, unmirrored)
            own = sum(1 for flags in _flags(own_folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
            plain = sum(1 for flags in _flags(unmirrored_folder / "snapshot" / "scene.json") if flags & INSTANCE_FLAG_MIRRORED)
            evidence = {"mirrored_instances": own, "unmirrored_capture_mirrored_instances": plain, "ok": own == 1 and plain == 0}
            if not evidence["ok"]:
                reasons.append(f"mirrored instances: {own} in {name} (expected 1) and {plain} in {unmirrored} (expected 0)")
            passed = passed and evidence["ok"]
            equal = (own_folder / "engine.pfm").read_bytes() == (unmirrored_folder / "engine.pfm").read_bytes()
            differing = _differing(np, candidate, ref.read_pfm(unmirrored_folder / "engine.pfm"))
            result["evidence"] = evidence
            result["identity"] = {"of": unmirrored, "gated": False, "equal": bool(equal), "differing_pixels": differing}
        result["pass"] = bool(passed)
        result["controls"] = controls
        if not passed:
            result["reason"] = "; ".join(reasons) if reasons else "RAS-6 not met"
        print(f"{name}: mask {m['mask_pixels']} band {m['band_pixels']} roi {m['roi_pixels']} kept {m['kept_fraction']:.4f} misses {misses} "
              f"mean {m['mean']:.6f} p99 {m['p99']:.6f}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras6-dispersion: invalid run: {type(error).__name__}: {error}") from error


def ras6_ignored(context, name, spec, folder):
    """The RT transport (`@rt-transport`) and probes (`@probes`) ignore KHR_materials_dispersion (the ticket's "0 ULP between dispersion 0 and
    20", RB6): byte identity of the rig's own `engine.pfm` with need 0's (the same run with `/dispersion=0`).  The evidence proves the runs were
    the intended ones, so that a byte-equal pair of wrong runs cannot pass: both reports name the transport as the effective transmission
    (`transparency.transmission_effective`) and the own snapshot's two slab materials carry word 17 = RIG_DISPERSIONS (need 0's: 0.0 and 0.0)."""
    variant = name.rsplit("@", 1)[-1]
    if variant not in TRANSPORTS:
        raise ValueError(f"ras6-ignored: {name!r} does not end in one of the transports {tuple(TRANSPORTS)}")
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        need = spec.get("needs", [])[0]
        problem = _missing(folder, name, [(name, "engine.pfm"), (need, "engine.pfm"), (name, "report.json"), (need, "report.json"),
                                          (name, "snapshot/scene.json"), (need, "snapshot/scene.json")])
        if problem:
            return _finish(folder, problem)
        need_folder = sibling(folder, name, need)
        a_path, b_path = folder / "engine.pfm", need_folder / "engine.pfm"
        equal = a_path.read_bytes() == b_path.read_bytes()
        differing = _differing(np, ref.read_pfm(a_path), ref.read_pfm(b_path))
        expected = TRANSPORTS[variant]
        effective = [_field(json.loads((where / "report.json").read_text()), "transparency", "transmission_effective") for where in (folder, need_folder)]
        words = [_dispersion_words(where / "snapshot" / "scene.json") for where in (folder, need_folder)]
        evidence = {"transmission_effective": {"own": effective[0], "need": effective[1], "expected": expected},
                    "dispersion_words": {"own": words[0], "need": words[1]},
                    "ok": effective == [expected, expected] and words[0] == RIG_DISPERSIONS and words[1] == [0.0] * len(RIG_DISPERSIONS)}
        reasons = []
        if not equal:
            reasons.append(f"{differing} pixels differ from {need}: the {expected} transport does not ignore the dispersion")
        if not evidence["ok"]:
            reasons.append(f"evidence: transmission_effective is {effective[0]!r} in {name} and {effective[1]!r} in {need} (expected {expected!r} in both), "
                           f"slab dispersion words {words[0]} and {words[1]} (expected {RIG_DISPERSIONS} and {[0.0] * len(RIG_DISPERSIONS)})")
        result = {"pass": bool(equal and evidence["ok"]), "equal": bool(equal), "differing_pixels": differing, "of": need, "evidence": evidence,
                  "controls": {}}
        if reasons:
            result["reason"] = "; ".join(reasons)
        print(f"{name}: equal {bool(equal)} differing {differing} transport {expected} evidence {evidence['ok']}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras6-ignored: invalid run: {type(error).__name__}: {error}") from error


def ras4_liquid_dispersion(context, name, spec, folder):
    """Report-only (directive R5, brief 29 R6): `tools/f16_raster_reference.py liquid --dispersion` (28a1's closed form with one scene-depth
    sample and per-channel paths) against the dispersive liquid row's own capture over the water ROI, the per-channel metric of RAS-6.
    The routing evidence (one routed liquid instance and material, `LIQUID_ROUTED`) and the statistics are published; `pass` stays True
    whatever the numbers (an invalid run still raises)."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        problem = _missing(folder, name, [(name, "engine.pfm"), (name, "report.json"), (name, "snapshot")])
        if problem:
            return _finish(folder, problem)
        import f16_raster_reference as raster
        thresholds = ref.load_thresholds()
        candidate = ref.read_pfm(folder / "engine.pfm")
        transparency = json.loads((folder / "report.json").read_text())["transparency"]
        instances, materials = transparency["raster_transport_instances"], transparency["raster_transport_materials"]
        reasons = []
        if instances != LIQUID_ROUTED:
            reasons.append(f"raster_transport_instances {instances}, expected {LIQUID_ROUTED}")
        if materials != LIQUID_ROUTED:
            reasons.append(f"raster_transport_materials {materials}, expected {LIQUID_ROUTED}")
        routing_ok = not reasons
        liquid = _reference(raster, ref, folder / "snapshot", folder / "reference")
        m, _ = ras6_metric(np, thresholds, candidate, liquid["image"], liquid["roi"], liquid["mask"])
        if m["void"]:
            reasons.append(f"the ROI keeps {m['kept_fraction']:.4f} of the mask (void)")
        result = {"pass": True, "report_only": True, "mean": m["mean"], "p95": m["p95"], "p99": m["p99"], "kept_fraction": m["kept_fraction"],
                  "roi_pixels": m["roi_pixels"], "routing": "ok" if routing_ok else "mismatch", "raster_transport_instances": instances,
                  "raster_transport_materials": materials, "path_mean": liquid["report"].get("path_mean"),
                  "exit_margin_min": liquid["report"].get("exit_margin_min"), "controls": {}}
        if reasons:
            result["reason"] = "; ".join(reasons)
        print(f"{name}: mean {m['mean']:.6f} p95 {m['p95']:.6f} p99 {m['p99']:.6f} roi {m['roi_pixels']}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"ras4-liquid-dispersion: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"ras6-dispersion": ras6_dispersion, "ras6-ignored": ras6_ignored, "ras4-liquid-dispersion": ras4_liquid_dispersion}
