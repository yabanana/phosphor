"""F16 ticket 26b: the raster-glass orbit clip `clip-glass-orbit` (decision 04 item 5, its raster-glass half) and the evaluator of the
report-only fogged raster glass `ras-thin-smooth@fog` (directive S12) of tools/f16_check.py (schema: tools/f16_keys/04.py).

`clip-glass-orbit` judges the captures of `tools/f16_clip_check.py --run --only glass-seeds-<b>` (b = 0 ... 3) then `--only glass`, all
with `--out <f16_check out>/clip-glass-orbit`; f16_check starts no process for it.  It passes exactly when `clip-glass-orbit` meets every
F13.6 check (thresholds of tools/f13_f14_check.py, imported by the clip tool) on `pane-g` against the converged control (8 seeds, halves
A / B, self-test at a third of the gates); its controls `stale-clip` (04's delayed control) and `lag` (the engine's one-frame lag of the
transparent composite, `--debug-transparency-corrupt lag`) must each exceed the error-change ghost bound on `pane-g`.  Every case folder
must hold a valid capture of the raster glass: no fallback draw, the Transparency pass at the last frame, one raster-transport instance
(pane G) and an opaque colour pyramid.

`ras-thin-smooth@fog` (report-only, never asserted; its key line joins KEYS in the orchestrator's activation commit after tickets 17
and 17b, never before: a selected key with a scene is captured, and the fogged capture needs 17's fog row of the raster glass and 17b's
per-capture `folder_extra` for the volume-oracle directory, which the engine refuses to reuse): ticket 25b's `ras-thin-smooth` with 25b's
common (R11) arguments and its `@fog` suffix; it needs the unfogged `ras-thin-smooth@model` capture and publishes, over the eroded pane
map of tools/f16_raster_compare.py, the per-pane Rec. 709 luminance mean and p99 of both captures, the non-finite and negative pixel
counts of the fogged one, its routing count, the report's lighting flags, the snapshots' environment and lights, and two 8-bit sRGB
images.

Module-level imports are json, pathlib and sys only (load_registry executes every module in every f16_check run, some under plain
`python3 -I` without numpy, and registry tests copy the module into a temporary folder): f16_clip_check, numpy, tools/f16_reference.py and
tools/f16_raster_compare.py are imported inside functions.  No number appears in KEYS.
"""

import json
import pathlib
import sys

# f16-keys begin
KEYS = {
    "clip-glass-orbit": {"gate": "temporal", "kind": "glass-clip", "owner": "26b", "threshold": None, "controls": ["stale-clip", "lag"], "scene": None, "gated": True},
    "ras-thin-smooth@fog": {"gate": None, "kind": "ras-thin-fog-report", "owner": "26b", "threshold": None, "controls": [], "scene": "ras-thin-smooth", "gated": False, "needs": ["ras-thin-smooth@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1"], "folder_extra": ["--volume-oracle", "oracle"]},
}
# f16-keys end

ACTIVATES = ["clip-glass-orbit", "pending:temporal:26b", "ras-thin-smooth@fog"]
CLIP_OUT = {"glass": "clip-glass-orbit", "glass-fog": "clip-glass-fog"}   # the clip tool's --out inside the f16_check out
# Copied from tools/f16_keys/25b.py (registry modules are loaded by path, never imported): the R11 arguments and the @fog suffix (the
# fogged key's `extra`; its volume-oracle directory is a per-capture `folder_extra`, never a token here).
R11_EXTRA = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
FOG_EXTRA = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous",
             "--debug-lighting", "1"]
FOG_RIG = "ras-thin-smooth"
GLASS_ROUTED = 1   # pane G: the glass rig's one raster-transport instance
FOG_ROUTED = 4     # the four panes of ras-thin-smooth (tools/f16_raster_compare.py PANES)
# report.lighting fields published by the fog report (src/diagnostics/bench_report.cpp:194, :205-209)
FOG_LIGHTING_FIELDS = ("atmosphere", "fog", "clouds", "fog_homogeneous", "sun_index", "volume_oracle")


def _f16_clip_check():
    tools = str(pathlib.Path(__file__).resolve().parents[1])
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_clip_check
    return f16_clip_check


def _read_report(case_dir):
    """The parsed report.json of a case folder, or None when missing or not JSON."""
    try:
        data = json.loads((pathlib.Path(case_dir) / "report.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def case_problems(case_dir, frames=None):
    """Validity problems of one case folder (empty = valid): log, fallback draws, report, the Transparency pass, the raster glass, the
    frame count."""
    f16_clip_check = _f16_clip_check()
    case_dir = pathlib.Path(case_dir)
    problems = []
    log = case_dir / "log.txt"
    if not log.is_file():
        problems.append("no log.txt")
    else:
        draws = f16_clip_check.fallback_draws(log.read_text(errors="replace"))   # src/pipeline/pipeline_registry.cpp:24-30
        if draws is None or draws > 0:
            problems.append(f"fallback draws {draws} (the capture must have none)")
    report = _read_report(case_dir)
    if report is None:
        problems.append("no readable report.json")
    else:
        transparency = report.get("transparency")
        if not isinstance(transparency, dict):
            transparency = {}
        # src/diagnostics/bench_report.cpp:221 (pass_present), :232 (pyramid_bytes), :236 (raster_transport_instances)
        if transparency.get("pass_present") is not True:
            problems.append("report.json transparency.pass_present is not true")
        routed = transparency.get("raster_transport_instances")
        if routed != GLASS_ROUTED:
            problems.append(f"report.json transparency.raster_transport_instances is {routed!r}, expected {GLASS_ROUTED} (pane G)")
        pyramid = transparency.get("pyramid_bytes")
        if type(pyramid) is not int or pyramid <= 0:
            problems.append(f"report.json transparency.pyramid_bytes is {pyramid!r}: the raster glass samples no pyramid")
    if frames is not None:
        count = len(list((case_dir / "linear").glob("frame-*.pfm")))
        if count != frames:
            problems.append(f"{count} linear frames, expected {frames}")
    return problems


def _validity(group, group_dir, lag):
    """Raise CaptureFailed naming every `case: problem`."""
    f16_clip_check = _f16_clip_check()
    problems = []
    state = f16_clip_check.control_state(group_dir)
    a, b, names = state.get("A"), state.get("B"), state.get("seeds")
    expected = {f"{group.name}-control-{k}" for k in range(group.control_seeds)}
    seeds_ok = (type(a) is int and type(b) is int and a == b == group.control_seeds // 2 and isinstance(names, list)
                and len(set(map(str, names))) == len(names) and set(names) == expected)
    if not seeds_ok:
        problems.append(f"seeds: control-state is not the complete seed set (A {a!r}, B {b!r}, seeds {names!r}; "
                        f"expected {group.control_seeds // 2} per half, names {group.name}-control-0 ... {group.control_seeds - 1})")
        names = []
    for name in names:
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name))
    for name in (group.candidates[0], lag):
        problems.extend(f"{name}: {p}" for p in case_problems(group_dir / name, frames=group.frames))
    if problems:
        raise f16_clip_check.CaptureFailed("; ".join(problems))


def _failed_checks(result):
    return sorted(f"{roi}.{check}" for roi, row in result["rois"].items() for check, ok in row["checks"].items() if not ok)


def judge_glass(folder, group=None):
    """The result dict for the clip runner's out `folder`; NEVER raises (an invalid run is `pass` false with `invalid` true)."""
    try:
        f16_clip_check = _f16_clip_check()
        folder = pathlib.Path(folder)
        group = group or f16_clip_check.CLIP_GROUPS[f16_clip_check.GLASS_GROUP]
        roi = f16_clip_check.GLASS_ROI
        group_dir = folder / group.name
        _validity(group, group_dir, f16_clip_check.GLASS_LAG)
        entry = f16_clip_check.evaluate_group(group, folder)
        self_test = entry["control_self_test"]
        if self_test["converged"] is False:
            not_judged = {"fails_gate": False, "reason": "not judged"}
            return {"pass": False, "reason": "the converged control is not converged (self-test at a third of the gates): nothing is judged",
                    "control_self_test": self_test, "controls": {"stale-clip": dict(not_judged), "lag": dict(not_judged)}}
        control = group_dir / group.control / "linear"
        lag_result = f16_clip_check.evaluate(control, group_dir / f16_clip_check.GLASS_LAG / "linear", group.config())
        lag_fails = not lag_result["rois"][roi]["checks"]["ghost_support"]
        candidate = entry["candidates"][group.candidates[0]]
        state = f16_clip_check.control_state(group_dir)
        result = {"pass": candidate["passed"], "candidate": candidate, "lag_clip": lag_result, "control_self_test": self_test,
                  "seeds": {"A": state["A"], "B": state["B"], "names": state["seeds"]},
                  "controls": {"stale-clip": {"fails_gate": entry["negative"]["fails_gate"], "rois": entry["negative"]["rois"]},
                               "lag": {"fails_gate": lag_fails, roi: lag_result["rois"][roi]}}}
        if not candidate["passed"]:
            result["reason"] = f"candidate failed {_failed_checks(candidate)}"
        return result
    except Exception as error:  # noqa: BLE001 - validity failures and every other failure are an invalid run
        return {"pass": False, "invalid": True, "reason": f"invalid run: {type(error).__name__}: {error}"}


def evaluate_glass_clip(context, name, spec, folder):
    path = pathlib.Path(context["out"]) / CLIP_OUT["glass"]
    result = judge_glass(path)
    result["note"] = f"judged in {path}"
    return result


def sanitize(name):
    import re
    return re.sub(r"[/:=]", "_", name)


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/25b.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _fog_tools():
    import numpy as np
    tools = str(pathlib.Path(__file__).resolve().parents[1])
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import f16_raster_compare as compare
    import f16_reference as ref
    return np, ref, compare


def srgb8(np, image):
    """(H, W, 3) uint8: the sRGB encoding of the linear image clamped to [0, 1] (non-finite values as 0)."""
    x = np.clip(np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.round(s * 255.0).astype(np.uint8)


def write_ppm(path, pixels):
    """A binary P6 PPM of (H, W, 3) uint8 pixels, rows top first."""
    height, width = pixels.shape[:2]
    pathlib.Path(path).write_bytes(f"P6\n{width} {height}\n255\n".encode() + pixels.tobytes())


def _environment(folder):
    """The exported snapshot's declared environment (`sky`) and lights, or "not available"."""
    try:
        data = json.loads((pathlib.Path(folder) / "snapshot" / "scene.json").read_text())
        return {"sky": data["sky"], "lights": [{k: light.get(k) for k in ("type", "direction", "color", "intensity")} for light in data["lights"]]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "not available"


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def ras_thin_fog_report(context, name, spec, folder):
    """Report-only: the fogged raster glass beside the unfogged capture of need 0; NEVER raises."""
    folder = pathlib.Path(folder)
    try:
        np, ref, compare = _fog_tools()
        model = sibling(folder, name, spec["needs"][0])
        for path in (folder / "engine.pfm", folder / "report.json", model / "engine.pfm"):
            if not path.is_file():
                return _finish(folder, {"pass": False, "reason": f"missing {path}: select {name}", "controls": {}})
        fog, unfogged = ref.read_pfm(folder / "engine.pfm"), ref.read_pfm(model / "engine.pfm")
        if fog.shape != unfogged.shape:
            raise ValueError(f"the fogged capture is {fog.shape}, the unfogged one {unfogged.shape}")
        report = json.loads((folder / "report.json").read_text())
        height, width = fog.shape[:2]
        panes = compare.pane_map(FOG_RIG, width, height)
        roi = compare.erode_same(panes)
        luma = np.asarray(ref.LUMA, dtype=np.float64)
        finite = np.isfinite(fog).all(axis=-1)
        nonfinite = int((~finite).sum())
        negative = int((finite & (np.nan_to_num(fog) < 0.0).any(axis=-1)).sum())
        fog_y = np.nan_to_num(np.asarray(fog, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ luma
        unfogged_y = np.asarray(unfogged, dtype=np.float64) @ luma
        per_pane = [{"pane": f["pane"], "pixels": f["pixels"], "fog": {"mean": f["mean"], "p99": f["p99"]},
                     "unfogged": {"mean": u["mean"], "p99": u["p99"]}}
                    for f, u in zip(compare.per_pane(fog_y[roi], roi, panes), compare.per_pane(unfogged_y[roi], roi, panes))]
        transparency = report.get("transparency") if isinstance(report.get("transparency"), dict) else {}
        lighting = report.get("lighting") if isinstance(report.get("lighting"), dict) else {}
        routed = transparency.get("raster_transport_instances")
        write_ppm(folder / "fog-8bit.ppm", srgb8(np, fog))
        write_ppm(folder / "unfogged-8bit.ppm", srgb8(np, unfogged))
        reasons = []
        if nonfinite:
            reasons.append(f"{nonfinite} non-finite pixels")
        if negative:
            reasons.append(f"{negative} negative pixels (the composite clamps every row)")
        if routed != FOG_ROUTED:
            reasons.append(f"raster_transport_instances {routed!r}, expected {FOG_ROUTED}")
        if lighting.get("fog") is not True or lighting.get("fog_homogeneous") is not True:
            reasons.append("report.lighting.fog and fog_homogeneous are not both true")
        result = {"pass": not reasons, "report_only": True, "per_pane": per_pane, "roi_pixels": int(roi.sum()), "nonfinite_pixels": nonfinite,
                  "negative_pixels": negative, "raster_transport_instances": routed,
                  "lighting": {k: lighting.get(k) for k in FOG_LIGHTING_FIELDS},
                  "environment": {"fog": _environment(folder), "unfogged": _environment(model)},
                  "images": {"hdr": str(folder / "engine.pfm"), "unfogged_hdr": str(model / "engine.pfm"),
                             "srgb8": str(folder / "fog-8bit.ppm"), "unfogged_srgb8": str(folder / "unfogged-8bit.ppm")},
                  "controls": {}}
        if reasons:
            result["reason"] = "; ".join(reasons)
        means = " ".join(f"{p['fog']['mean']:.6f}/{p['unfogged']['mean']:.6f}" for p in per_pane)
        print(f"{name}: roi {int(roi.sum())} nonfinite {nonfinite} negative {negative} routed {routed} mean fog/unfogged {means}")
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - every failure after the inputs exist is an invalid run, never an exception
        return {"pass": False, "invalid": True, "reason": f"invalid run: {type(error).__name__}: {error}", "controls": {}}


KINDS = {"glass-clip": evaluate_glass_clip, "ras-thin-fog-report": ras_thin_fog_report}
