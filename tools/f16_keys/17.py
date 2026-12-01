"""F16 ticket 17 (runner side, brief 17b): the FOG-1 / FOG-2 keys over the fog-pane rigs of ticket 04's bench
(`TransparencyValidation::fogScenarios()`), the CSM froxel-source rerun of FOG-1 and the report-only fog-pane-400 capture set.

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  fog1           FOG-1: the fogged blended pane `(1 - a) bg + a (C T + L)` against the closed form of decision 05 evaluated on the engine's own
                 froxel buffers (`--export-fog`), on each pane minus its 1-pixel silhouette band, p99 of the relative luminance error against
                 `gates.fog1`; the control `fog-opaque-depth` is the capture of `--debug-transparency-corrupt fog-opaque-depth` judged the
                 same way against the SAME reference (the control changes only the transparent rows and the composite, so the plain run's
                 opaque image and buffers are the reference's) and must exceed the gate.
                 PRECONDITION (the ticket's independent validation, recorded first): with a = 1 and C = 0 the reference reproduces the
                 engine's fog of the opaque black quads (`fog-pane-black`) to a third of the gate; otherwise the run is void (an invalid
                 run, verdict 3), never a gate fail.
  fog2           FOG-2: the same pane against the analytic homogeneous medium T = exp(-sigma s), L = J (1 - T) / sigma of the oracle file
                 (sigma and J from `settings`), mean of the relative error against `gates.fog2`; the control `extinction-doubled` is the
                 reference with the extinction doubled against the SAME capture and must exceed the gate on pane B.
  fog-ap-report  the aerial-perspective term the blended row omits (decision 05), reported on the far pane at both hours: the opaque twin
                 (`/opaque=1`) receives it, so `alpha * (Y(opaque) - Y(C))` per pane pixel is the omitted term (report only, never asserted).
`--volume-oracle` takes a DIRECTORY (src/core/launch_options.cpp:728) and writes one file per frame, so every capture key carries the field
`folder_extra` (tools/f16_check.py): `<key folder>/oracle` and `<key folder>/fog` (the froxel export of `--export-fog`).
Module level is stdlib only (plan mode runs without numpy); numpy and tools/f16_reference.py are imported inside the evaluators (an
ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an invalid run (RuntimeError, verdict
3).  No number appears in KEYS.
"""
import json
import pathlib
import re
import sys

UV_COMMAND = "uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --evaluate ..."
FRAME = 127  # the --capture-linear-frame of every capture key, hence the frame `--export-fog` writes (src/renderer/fog_export_files.h:37-39)
EXPORT_DIRECTORY = "fog"  # the value of `--export-fog` in FOG_FOLDER, relative to the key's folder

FOG_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"]
FOG_CSM_EXTRA = ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"]
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]
FOG_ORACLE = "oracle/frame-000127-view-0.json"  # frame-<frame, 6 digits>-view-<view>.json, src/platform/metal/volume_diagnostics.cpp:142-143; frame 127
# is the --capture-linear-frame of the capture keys (frames count from 0 with --warmup 0), view 0 the bench's single view
AP_EXTRA_12 = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]
AP_EXTRA_7 = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]

# f16-keys begin
KEYS = {
    "fog-pane@fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-bg@fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-bg", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-black@fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-black", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane@fog@fog-opaque-depth": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--debug-transparency-corrupt", "fog-opaque-depth"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane": {"gate": "FOG-1", "kind": "fog1", "owner": "17", "threshold": "fog1", "controls": ["fog-opaque-depth"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@fog", "fog-pane-bg@fog", "fog-pane-black@fog", "fog-pane@fog@fog-opaque-depth"]},
    "fog-pane@fog2": {"gate": "FOG-2", "kind": "fog2", "owner": "17", "threshold": "fog2", "controls": ["extinction-doubled"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@fog", "fog-pane-bg@fog"]},
    "fog-pane@csm-fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-bg@csm-fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-bg", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-black@csm-fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-black", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane@csm-fog@fog-opaque-depth": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--debug-transparency-corrupt", "fog-opaque-depth"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-csm": {"gate": "FOG-1", "kind": "fog1", "owner": "17", "threshold": "fog1", "controls": ["fog-opaque-depth"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@csm-fog", "fog-pane-bg@csm-fog", "fog-pane-black@csm-fog", "fog-pane@csm-fog@fog-opaque-depth"]},
    "fog-pane-400@h12": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400/opaque=1@h12": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400/opaque=1", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400@h7": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400/opaque=1@h7": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400/opaque=1", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400": {"gate": None, "kind": "fog-ap-report", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400", "gated": False, "own_capture": False, "needs": ["fog-pane-400@h12", "fog-pane-400/opaque=1@h12", "fog-pane-400@h7", "fog-pane-400/opaque=1@h7"]},
}
# f16-keys end

ACTIVATES = ["fog-pane", "fog-pane@fog2", "fog-pane-csm", "fog-pane-400", "pending:FOG-1:17", "pending:FOG-2:17"]


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/10.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _tools():
    try:
        import numpy as np
        tools = str(pathlib.Path(__file__).resolve().parents[1])
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference as ref
    except ImportError as error:
        raise RuntimeError(f"the fog kinds need numpy and tools/f16_reference.py ({error}); run the runner as: {UV_COMMAND}") from error
    return np, ref


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _load(ref, folder, name, others):
    """({other: image}, None), or (None, the failing result) when a sibling capture (or, for a need that carries `folder_extra`, its froxel
    export's params.json) is missing: the reason names the missing file and the key to select."""
    images = {}
    for other in others:
        base = sibling(folder, name, other)
        required = [base / "engine.pfm"]
        if "folder_extra" in KEYS.get(other, {}):
            required.append(base / EXPORT_DIRECTORY / "params.json")
        for path in required:
            if not path.is_file():
                return None, {"pass": False, "reason": f"missing {path}: select {other}", "controls": {}}
        images[other] = ref.read_pfm(base / "engine.pfm")
    return images, None


def _per_pane(panes, field):
    """`A 0.001234, B 0.000567`: one field of every pane of a fog_pane_error result."""
    return ", ".join("%s %.6f" % (pane, row[field]) for pane, row in panes.items())


def _export(ref, folder, name, need):
    """The froxel export of the capture `need`, which must be the captured frame (`fogExportFrame` = the --capture-linear-frame)."""
    export = ref.read_fog_export(sibling(folder, name, need) / EXPORT_DIRECTORY)
    frame = export["params"].get("frame")
    if frame != FRAME:
        raise RuntimeError(f"the fog export of {need} is frame {frame}, not the captured frame {FRAME}")
    return export


def fog1(context, name, spec, folder):
    """FOG-1 (see the module docstring); needs, in order: the pane capture, the background twin, the black twin, the control capture."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec["needs"]
        images, problem = _load(ref, folder, name, needs)
        if problem:
            return _finish(folder, problem)
        pane_key, background_key, black_key, control_key = needs
        thresholds = ref.load_thresholds()
        gate = thresholds["gates"][spec["threshold"]]
        pane_export, black_export = _export(ref, folder, name, pane_key), _export(ref, folder, name, black_key)
        masks = ref.fog_pane_masks(pane_export["params"])
        validation = ref.fog_black_validation(images[black_key], black_export, ref.fog_pane_masks(black_export["params"]), thresholds)
        if not validation["ok"]:
            reason = (f"FOG-1 validation: the engine's fog of the opaque black quads differs from the closed form beyond a third of the gate "
                      f"(p99 {validation['p99']}, limit {validation['limit']:.6f}): the reference is not validated")
            _finish(folder, {"pass": False, "void": True, "reason": reason, "controls": {}, "validation": validation})
            raise RuntimeError(reason)
        reference = ref.fog1_reference(images[background_key], pane_export, masks)
        m = ref.fog_pane_error(images[pane_key], reference, masks, thresholds)
        passed = (not m["void"]) and all(pane["p99"] <= gate["p99"] for pane in m["panes"].values())
        c = ref.fog_pane_error(images[control_key], reference, masks, thresholds)
        result = {"pass": bool(passed), "void": m["void"], "validation": validation, "panes": m["panes"], "max_p99": m["max_p99"],
                  "controls": {"fog-opaque-depth": {"fails_gate": bool(c["max_p99"] > gate["p99"]),
                                                    "p99": {pane: row["p99"] for pane, row in c["panes"].items()}}}}
        if not passed:
            result["reason"] = (f"FOG-1: p99 per pane ({_per_pane(m['panes'], 'p99')}), gate {gate['p99']}, kept fractions "
                                f"({_per_pane(m['panes'], 'kept_fraction')})" + (" (void)" if m["void"] else ""))
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"fog1: invalid run: {type(error).__name__}: {error}") from error


def fog2(context, name, spec, folder):
    """FOG-2 (see the module docstring); needs, in order: the pane capture (its folder holds the oracle directory and the export) and the
    background twin."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec["needs"]
        images, problem = _load(ref, folder, name, needs)
        if problem:
            return _finish(folder, problem)
        pane_key, background_key = needs
        oracle_path = sibling(folder, name, pane_key) / FOG_ORACLE
        if not oracle_path.is_file():
            raise RuntimeError(f"missing {oracle_path}: select {pane_key} (--volume-oracle takes a directory: the oracle of the captured frame "
                               f"is {FOG_ORACLE})")
        oracle = json.loads(oracle_path.read_text())
        if oracle.get("frame") != FRAME:
            raise RuntimeError(f"the oracle {oracle_path} is frame {oracle.get('frame')}, not the captured frame {FRAME}")
        for field in ("fixture_extinction_m_inv", "fixture_source"):  # src/platform/metal/volume_diagnostics.cpp:118
            if field not in (oracle.get("settings") or {}):
                raise RuntimeError(f"the oracle {oracle_path} has no settings.{field}")
        params = _export(ref, folder, name, pane_key)["params"]
        thresholds = ref.load_thresholds()
        gate = thresholds["gates"][spec["threshold"]]
        masks = ref.fog_pane_masks(params)
        m = ref.fog_pane_error(images[pane_key], ref.fog2_reference(images[background_key], params, oracle, masks), masks, thresholds)
        passed = (not m["void"]) and all(pane["mean"] <= gate["mean"] for pane in m["panes"].values())
        doubled = ref.fog2_reference(images[background_key], params, oracle, masks, extinction_scale=2.0)
        c = ref.fog_pane_error(images[pane_key], doubled, masks, thresholds)
        result = {"pass": bool(passed), "void": m["void"], "panes": m["panes"], "max_mean": m["max_mean"],
                  "controls": {"extinction-doubled": {"fails_gate": bool(c["panes"]["B"]["mean"] > gate["mean"]),
                                                      "mean": {pane: row["mean"] for pane, row in c["panes"].items()}}}}
        if not passed:
            result["reason"] = (f"FOG-2: mean per pane ({_per_pane(m['panes'], 'mean')}), gate {gate['mean']}, kept fractions "
                                f"({_per_pane(m['panes'], 'kept_fraction')})" + (" (void)" if m["void"] else ""))
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"fog2: invalid run: {type(error).__name__}: {error}") from error


def fog_ap_report(context, name, spec, folder):
    """The omitted aerial-perspective term on the far pane (see the module docstring), per hour; needs, in order: the blended and the
    opaque capture at 12, the blended and the opaque capture at 7.  Report only: `pass` is True."""
    np, ref = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec["needs"]
        images, problem = _load(ref, folder, name, needs)
        if problem:
            return _finish(folder, problem)
        colour_luminance = float(ref.luminance(np.asarray(ref.FOG_PANE_COLOUR, dtype=np.float64)))
        hours, kept = {}, None
        for hour, blended_key, opaque_key in (("12", needs[0], needs[1]), ("7", needs[2], needs[3])):
            blended, opaque = images[blended_key], images[opaque_key]
            if blended.shape != opaque.shape:
                raise ValueError(f"the captures of {blended_key} and {opaque_key} differ in size ({blended.shape}, {opaque.shape})")
            height, width = blended.shape[:2]
            mask, roi, _ = ref.fog_pane_masks(ref.fog_camera_params(width, height), ref.FOG_PANE_400, width, height)["far"]
            if not roi.any():
                raise ValueError(f"the far pane covers no pixel of the {width} x {height} capture of {blended_key}")
            omitted = np.abs(ref.FOG_PANE_ALPHA * (ref.luminance(opaque)[roi] - colour_luminance))
            blended_mean = float(ref.luminance(blended)[roi].mean())
            hours[hour] = {"mean": float(omitted.mean()), "max": float(omitted.max()), "mean_relative": float(omitted.mean()) / blended_mean,
                           "max_relative": float(omitted.max()) / blended_mean, "blended_luminance": blended_mean}
            kept = {"mask_pixels": int(mask.sum()), "roi_pixels": int(roi.sum())}
        result = {"pass": True, "hours": hours, "kept_fraction": kept["roi_pixels"] / kept["mask_pixels"], **kept,
                  "note": "report only: alpha (Y(opaque twin) - Y(C)) on the far pane's roi, decision 05's omitted aerial-perspective term"}
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"fog-ap-report: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"fog1": fog1, "fog2": fog2, "fog-ap-report": fog_ap_report}
