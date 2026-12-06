"""F16 ticket 14b (runner side, brief 14b1): the COLOR_0 and texture-transform keys of the lit blended surfaces.

glTF captures (kind `gltf-scene`, ticket 04's key kind): the plane of tools/f15_vertex_color_check.py written by its `write` mode under
build/f16-assets/14b/<key folder>/plane.gltf (tools/f16_vc_assets.py writes every asset of ASSETS; the runner runs from the repository
root, as every procedure does), captured with `--scene <asset> --bench 4 --corpus-rig 0,0` in place of the bench scene (`omit` drops
`--material-scenario`), 14a's LIT-1 flags otherwise.  Bench captures: the lit-features / lit-textured rigs of ticket 04's bench
(`TransparencyValidation::litVariantScenarios()`).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  gltf-scene    a glTF capture: valid when its asset is the generator's current output (sha256) and the engine log names the corpus rig.
  vc-lit-pair   LIT-1 on `vc-lit-blend`: the blended alpha-1 plane against the opaque plane (the reference) on the plane mask minus a
                1-pixel band, p99 / max of the relative luminance error against `gates.lit1`; controls `sun` (the sun left out of the
                transparent light list) and `nocolor` (the plane without COLOR_0) must exceed the gate's max.
  vc-unlit      `vc-unlit-blend` (ticket acceptance): max |engine - CPU reference| over the sampled plane pixels <= VC_UNLIT_MAX (the F15
                predicate and reference of tools/f15_vertex_color_check.py); control `nocolor` must exceed VC_NOCOLOR_MIN.
  tt-twin       `lit-textured-tt` (ticket acceptance): column 0 of `lit-textured-alpha1` against column 0 of its `/tt-twin=1` capture (the
                inverted checker through a whole-period offset, battery attempt 4 decision D10: both sampled on the transformed branch), max abs
                <= TT_TWIN_MAX over the column mask minus a 1-pixel band; control `plain` (the `/tt-plain=1` capture) must exceed it and
                differ by more than one half (relative luminance) on at least half of that region.
  tt-xf         `lit-textured-xf` (battery decision D10, closure round): column 0 of `lit-textured-alpha1/xf-candidate=1` (scale 2, a quarter
                turn and an offset on the transformed branch) against column 0 of `/xf-twin=1` (the same checker pre-baked through that
                matrix, offset only), max abs <= TT_XF_MAX over the column mask minus a 1-pixel band; control `tt-gradient` (the
                candidate captured with `--debug-transparency-corrupt tt-gradient`: the transformed branch keeps the untransformed
                derivatives) must exceed it on at least TT_XF_CONTROL_FRACTION of that region.
  lit-stats     the report-only LIT-1 statistics (p99, max, mean of e) of `lit-features` and `lit-textured` (decision 12: not gated).
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py, tools/f16_lit_compare.py and
tools/f15_vertex_color_check.py are imported inside the evaluators (an ImportError is a RuntimeError naming the command), and any other
failure after the argument checks is an invalid run (RuntimeError, verdict 3).  No number appears in KEYS; the three acceptance bounds
below are the ticket's "Ticket acceptance" values, not decision-12 thresholds.
"""
import hashlib
import json
import pathlib
import re
import sys

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")
TOOLS = pathlib.Path(__file__).resolve().parents[1]
ASSET_BASE = TOOLS.parent  # the repository root the asset paths are relative to (tests point it at a temporary folder)

# The ticket's acceptance bounds (14b "Ticket acceptance"; VC_UNLIT_MAX is the F15 predicate, tools/f15_vertex_color_check.py `tol`).
VC_UNLIT_MAX = 0.004
VC_NOCOLOR_MIN = 0.1
TT_TWIN_MAX = 2e-3
# D10's twin key (a closure-round key, not a ticket bound).  Measured on the M5 Max (under API + shader validation, 35,996 pixels of column 0): the clean
# pair differs by at most 1.953e-3 = 2^-9, one half-precision step at values in [2, 4), on a single pixel (99.9 % of the pixels differ by less than
# 2.5e-4); the bound is two such steps, 2^-8.  The control (the defect moves the mip level by one) differs by up to 54 and exceeds the bound on 38.7 %
# of the region (flat cell interiors do not move), so the control must exceed it on at least a quarter of it.
TT_XF_MAX = 3.90625e-3
TT_XF_CONTROL_FRACTION = 0.25

LIT_EXTRA = ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms",
             "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]
ASSET_ROOT = "build/f16-assets/14b"

# key -> the generator's write arguments (tools/f15_vertex_color_check.py `scene_text(case, alpha_mode, base_alpha, plane)`).
ASSETS = {
    "vc-lit-blend-opaque": {"case": "lit", "alpha_mode": "opaque", "base_alpha": None, "plane": True},
    "vc-lit-blend-alpha1": {"case": "lit", "alpha_mode": "blend", "base_alpha": None, "plane": True},
    "vc-lit-blend-alpha1@sun": {"case": "lit", "alpha_mode": "blend", "base_alpha": None, "plane": True},
    "vc-lit-blend-nocolor": {"case": "lit-white", "alpha_mode": "blend", "base_alpha": None, "plane": True},
    "vc-unlit-blend@alpha1": {"case": "unlit", "alpha_mode": "blend", "base_alpha": None, "plane": True},
    "vc-unlit-blend-nocolor": {"case": "unlit-control", "alpha_mode": "blend", "base_alpha": None, "plane": True},
}


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def asset_path(name):
    """The repository-relative asset of a glTF key (its own folder: the sanitized key name)."""
    return f"{ASSET_ROOT}/{sanitize(name)}/plane.gltf"


def gltf_extra(name, *more):
    return ["--scene", asset_path(name), "--bench", "4", "--corpus-rig", "0,0", *LIT_EXTRA, *more]


# f16-keys begin
KEYS = {
    "vc-lit-blend-opaque": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": "vc-lit-blend-opaque", "gated": False, "extra": gltf_extra("vc-lit-blend-opaque"), "omit": ["--material-scenario"]},
    "vc-lit-blend-alpha1": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": "vc-lit-blend-alpha1", "gated": False, "extra": gltf_extra("vc-lit-blend-alpha1"), "omit": ["--material-scenario"]},
    "vc-lit-blend-alpha1@sun": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": "vc-lit-blend-alpha1", "gated": False, "extra": gltf_extra("vc-lit-blend-alpha1@sun", "--debug-transparency-corrupt", "sun"), "omit": ["--material-scenario"]},
    "vc-lit-blend-nocolor": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": "vc-lit-blend-nocolor", "gated": False, "extra": gltf_extra("vc-lit-blend-nocolor"), "omit": ["--material-scenario"]},
    "vc-lit-blend": {"gate": "LIT-1", "kind": "vc-lit-pair", "owner": "14b", "threshold": "lit1", "controls": ["sun", "nocolor"], "scene": None, "gated": True, "own_capture": False, "needs": ["vc-lit-blend-opaque", "vc-lit-blend-alpha1", "vc-lit-blend-alpha1@sun", "vc-lit-blend-nocolor"]},
    "vc-unlit-blend@alpha1": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": "vc-unlit-blend", "gated": False, "extra": gltf_extra("vc-unlit-blend@alpha1"), "omit": ["--material-scenario"]},
    "vc-unlit-blend-nocolor": {"gate": None, "kind": "gltf-scene", "owner": "14b", "threshold": None, "controls": [], "scene": "vc-unlit-blend-nocolor", "gated": False, "extra": gltf_extra("vc-unlit-blend-nocolor"), "omit": ["--material-scenario"]},
    "vc-unlit-blend": {"gate": None, "kind": "vc-unlit", "owner": "14b", "threshold": None, "controls": ["nocolor"], "scene": None, "gated": True, "own_capture": False, "needs": ["vc-unlit-blend@alpha1", "vc-unlit-blend-nocolor"]},
    "lit-features-opaque": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-features-opaque", "gated": False, "extra": LIT_EXTRA},
    "lit-features-alpha1": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-features-alpha1", "gated": False, "extra": LIT_EXTRA},
    "lit-features": {"gate": None, "kind": "lit-stats", "owner": "14b", "threshold": "lit1", "controls": [], "scene": "lit-features-alpha1", "gated": False, "own_capture": False, "needs": ["lit-features-opaque", "lit-features-alpha1"]},
    "lit-textured-opaque": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-opaque", "gated": False, "extra": LIT_EXTRA},
    "lit-textured-alpha1": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-alpha1", "gated": False, "extra": LIT_EXTRA},
    "lit-textured": {"gate": None, "kind": "lit-stats", "owner": "14b", "threshold": "lit1", "controls": [], "scene": "lit-textured-alpha1", "gated": False, "own_capture": False, "needs": ["lit-textured-opaque", "lit-textured-alpha1"]},
    "lit-textured-alpha1/tt-twin=1": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-alpha1/tt-twin=1", "gated": False, "extra": LIT_EXTRA},
    "lit-textured-alpha1/tt-plain=1": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-alpha1/tt-plain=1", "gated": False, "extra": LIT_EXTRA},
    "lit-textured-alpha1/xf-candidate=1": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-alpha1/xf-candidate=1", "gated": False, "extra": LIT_EXTRA},
    "lit-textured-alpha1/xf-twin=1": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-alpha1/xf-twin=1", "gated": False, "extra": LIT_EXTRA},
    "lit-textured-alpha1/xf-candidate=1@tt-gradient": {"gate": None, "kind": "support", "owner": "14b", "threshold": None, "controls": [], "scene": "lit-textured-alpha1/xf-candidate=1", "gated": False, "extra": [*LIT_EXTRA, "--debug-transparency-corrupt", "tt-gradient"]},
    "lit-textured-tt": {"gate": None, "kind": "tt-twin", "owner": "14b", "threshold": None, "controls": ["plain"], "scene": "lit-textured-alpha1", "gated": True, "own_capture": False, "needs": ["lit-textured-alpha1", "lit-textured-alpha1/tt-twin=1", "lit-textured-alpha1/tt-plain=1"]},
    "lit-textured-xf": {"gate": None, "kind": "tt-xf", "owner": "14b", "threshold": None, "controls": ["tt-gradient"], "scene": "lit-textured-alpha1/xf-candidate=1", "gated": True, "own_capture": False, "needs": ["lit-textured-alpha1/xf-candidate=1", "lit-textured-alpha1/xf-twin=1", "lit-textured-alpha1/xf-candidate=1@tt-gradient"]},
}
# f16-keys end

ACTIVATES = ["vc-lit-blend-opaque", "vc-lit-blend-alpha1", "vc-lit-blend-alpha1@sun", "vc-lit-blend-nocolor", "vc-lit-blend",
             "vc-unlit-blend@alpha1", "vc-unlit-blend-nocolor", "vc-unlit-blend", "lit-features", "lit-textured", "lit-textured-tt", "lit-textured-xf"]


def sibling(folder, own_name, other_name):
    """The folder of another key's capture next to `folder` (same out directory and suffix), as tools/f16_keys/10.py."""
    folder = pathlib.Path(folder)
    return folder.parent / (sanitize(other_name) + folder.name[len(sanitize(own_name)):])


def _tools():
    try:
        import numpy as np
        tools = str(TOOLS)
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f16_reference as ref
        import f16_lit_compare as compare
        import f15_vertex_color_check as vc
    except ImportError as error:
        raise RuntimeError(f"the 14b kinds need numpy, tools/f16_reference.py, tools/f16_lit_compare.py and tools/f15_vertex_color_check.py "
                           f"({error}); run the runner as: {UV_COMMAND}") from error
    return np, ref, compare, vc


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def asset_problem(vc, name, capture_folder):
    """None when the glTF key's asset is the generator's current output and its log names the corpus rig; else the reason."""
    spec = ASSETS.get(name)
    if spec is None:
        return f"{name} has no asset"
    asset = ASSET_BASE / asset_path(name)
    if not asset.is_file():
        return f"missing asset {asset}: run python3 -I tools/f16_vc_assets.py"
    expected = vc.scene_text(spec["case"], spec["alpha_mode"], spec["base_alpha"], spec["plane"]).encode()
    if hashlib.sha256(asset.read_bytes()).hexdigest() != hashlib.sha256(expected).hexdigest():
        return f"stale asset {asset}: run python3 -I tools/f16_vc_assets.py"
    log = pathlib.Path(capture_folder) / "engine.log"
    if not log.is_file():
        return f"missing {log}: select {name}"
    if "CORPUS_RIG: 1 instances" not in log.read_text(errors="replace"):  # testbench/scene_viewer.cpp:109-110
        return f"{log} names no corpus rig of one instance (the glTF was not loaded)"
    return None


def gltf_scene(context, name, spec, folder):
    """A glTF capture: functional validity (the runner checked the exit status) plus the asset and the corpus-rig line."""
    try:
        _, _, _, vc = _tools()
        problem = asset_problem(vc, name, folder)
        result = {"pass": problem is None, "asset": asset_path(name)}
        if problem:
            result["reason"] = problem
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"gltf-scene: invalid run: {type(error).__name__}: {error}") from error


def _gltf_images(ref, vc, folder, name, others):
    """({other: (image, log text)}, None), or (None, the failing result) when a capture is missing; a stale asset raises."""
    out = {}
    for other in others:
        capture = sibling(folder, name, other)
        path = capture / "engine.pfm"
        if not path.is_file():
            return None, {"pass": False, "reason": f"missing {path}: select {other}", "controls": {}}
        problem = asset_problem(vc, other, capture)
        if problem:
            raise ValueError(problem)
        out[other] = (ref.read_pfm(path), (capture / "engine.log").read_text(errors="replace"))
    return out, None


def vc_lit_pair(context, name, spec, folder):
    """LIT-1 on the COLOR_0 plane: alpha 1 blended against opaque on the plane mask minus a 1-pixel band; controls sun and nocolor."""
    np, ref, compare, vc = _tools()
    folder = pathlib.Path(folder)
    try:
        keys = ["vc-lit-blend-opaque", "vc-lit-blend-alpha1", "vc-lit-blend-alpha1@sun", "vc-lit-blend-nocolor"]
        images, problem = _gltf_images(ref, vc, folder, name, keys)
        if problem:
            return _finish(folder, problem)
        rigs = [vc.log_bounds(images[k][1]) for k in keys]
        if any(r != rigs[0] for r in rigs):
            raise ValueError(f"vc-lit-pair: the four captures frame different rigs ({rigs})")
        reference = images["vc-lit-blend-opaque"][0]
        if any(images[k][0].shape != reference.shape for k in keys):
            raise ValueError("vc-lit-pair: the captures differ in size")
        height, width = reference.shape[:2]
        centre, distance = rigs[0]
        mask = compare.plane_mask(width, height, distance, centre)
        thresholds = ref.load_thresholds()
        g = thresholds["gates"][spec["threshold"]]
        m = compare.lit1(images["vc-lit-blend-alpha1"][0], reference, mask, thresholds)
        passed = (not m["void"]) and m["p99"] <= g["p99"] and m["max"] <= g["max"]
        sun = compare.lit1(images["vc-lit-blend-alpha1@sun"][0], reference, mask, thresholds)
        nocolor = compare.lit1(images["vc-lit-blend-nocolor"][0], reference, mask, thresholds)
        result = {"pass": bool(passed), **m,
                  "controls": {"sun": {"fails_gate": bool(sun["max"] > g["max"]), "max": sun["max"]},
                               "nocolor": {"fails_gate": bool(nocolor["max"] > g["max"]), "max": nocolor["max"]}}}
        if not passed:
            result["reason"] = (f"LIT-1: p99 {m['p99']:.6f} (gate {g['p99']}), max {m['max']:.6f} (gate {g['max']}), "
                                f"kept fraction {m['kept_fraction']:.4f}" + (" (void)" if m["void"] else ""))
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"vc-lit-pair: invalid run: {type(error).__name__}: {error}") from error


def unlit_error(vc, pfm, log_text):
    """tools/f15_vertex_color_check.py `unlit_error` on one capture (linear path): max |engine - reference| over the sampled pixels."""
    image = vc.base.read_pfm(str(pfm))
    centre, distance = vc.log_bounds(log_text)
    worst = 0.0
    for px, py, x, y in vc.sample_pixels((distance, centre), (image[0], image[1])):
        want = vc.reference(x, y, "unlit")
        got = vc.pixel_pfm(image, px, py)
        worst = max(worst, max(abs(got[k] - want[k]) for k in range(3)))
    return worst


def vc_unlit(context, name, spec, folder):
    """The unlit COLOR_0 plane, blended at alpha 1, against the CPU reference (the F15 predicate); control: without COLOR_0."""
    _, ref, _, vc = _tools()
    folder = pathlib.Path(folder)
    try:
        keys = ["vc-unlit-blend@alpha1", "vc-unlit-blend-nocolor"]
        images, problem = _gltf_images(ref, vc, folder, name, keys)
        if problem:
            return _finish(folder, problem)
        error = unlit_error(vc, sibling(folder, name, keys[0]) / "engine.pfm", images[keys[0]][1])
        control = unlit_error(vc, sibling(folder, name, keys[1]) / "engine.pfm", images[keys[1]][1])
        result = {"pass": bool(error <= VC_UNLIT_MAX), "max_error": error,
                  "controls": {"nocolor": {"fails_gate": bool(control > VC_NOCOLOR_MIN), "max_error": control}}}
        if error > VC_UNLIT_MAX:
            result["reason"] = f"vc-unlit-blend: max |engine - reference| {error:.5f} > {VC_UNLIT_MAX}"
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"vc-unlit: invalid run: {type(error).__name__}: {error}") from error


def _bench_images(ref, folder, name, others):
    """({other: image}, None), or (None, the failing result) when a sibling capture is missing (tools/f16_keys/14a.py `_load`)."""
    images = {}
    for other in others:
        path = sibling(folder, name, other) / "engine.pfm"
        if not path.is_file():
            return None, {"pass": False, "reason": f"missing {path}: select {other}", "controls": {}}
        images[other] = ref.read_pfm(path)
    return images, None


def tt_twin(context, name, spec, folder):
    """Column 0 with KHR_texture_transform offset (1/16, 0) == the untransformed inverted-checker twin; control: the plain checker."""
    np, ref, compare, _ = _tools()
    folder = pathlib.Path(folder)
    try:
        keys = ["lit-textured-alpha1", "lit-textured-alpha1/tt-twin=1", "lit-textured-alpha1/tt-plain=1"]
        images, problem = _bench_images(ref, folder, name, keys)
        if problem:
            return _finish(folder, problem)
        candidate, twin, plain = (images[k] for k in keys)
        if not (candidate.shape == twin.shape == plain.shape):
            raise ValueError("tt-twin: the captures differ in size")
        height, width = candidate.shape[:2]
        roi = compare.erode(compare.grid_mask(width, height, columns=(0,)))
        if not roi.any():
            raise ValueError("tt-twin: the column-0 mask is empty")
        twin_max = float(np.abs(candidate - twin)[roi].max())
        plain_max = float(np.abs(candidate - plain)[roi].max())
        ya, yp = ref.luminance(candidate)[roi], ref.luminance(plain)[roi]
        changed = float((np.abs(ya - yp) / np.maximum(np.maximum(ya, yp), 1e-30) > 0.5).mean())
        result = {"pass": bool(twin_max <= TT_TWIN_MAX), "max_abs": twin_max, "roi_pixels": int(roi.sum()),
                  "controls": {"plain": {"fails_gate": bool(plain_max > TT_TWIN_MAX and changed >= 0.5), "max_abs": plain_max,
                                         "changed_fraction": changed}}}
        if twin_max > TT_TWIN_MAX:
            result["reason"] = f"lit-textured-tt: max abs {twin_max:.6f} > {TT_TWIN_MAX} on column 0"
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"tt-twin: invalid run: {type(error).__name__}: {error}") from error


def tt_xf(context, name, spec, folder):
    """D10: column 0 through scale 2 + a quarter turn + an offset == the pre-baked checker under an offset; control: the untransformed gradients."""
    np, ref, compare, _ = _tools()
    folder = pathlib.Path(folder)
    try:
        keys = ["lit-textured-alpha1/xf-candidate=1", "lit-textured-alpha1/xf-twin=1", "lit-textured-alpha1/xf-candidate=1@tt-gradient"]
        images, problem = _bench_images(ref, folder, name, keys)
        if problem:
            return _finish(folder, problem)
        candidate, twin, broken = (images[k] for k in keys)
        if not (candidate.shape == twin.shape == broken.shape):
            raise ValueError("tt-xf: the captures differ in size")
        height, width = candidate.shape[:2]
        roi = compare.erode(compare.grid_mask(width, height, columns=(0,)))
        if not roi.any():
            raise ValueError("tt-xf: the column-0 mask is empty")
        twin_max = float(np.abs(candidate - twin)[roi].max())
        broken_diff = np.abs(broken - twin)[roi]
        broken_max = float(broken_diff.max())
        over = float((broken_diff.max(axis=-1) > TT_XF_MAX).mean())
        result = {"pass": bool(twin_max <= TT_XF_MAX), "max_abs": twin_max, "roi_pixels": int(roi.sum()),
                  "controls": {"tt-gradient": {"fails_gate": bool(broken_max > TT_XF_MAX and over >= TT_XF_CONTROL_FRACTION),
                                               "max_abs": broken_max, "fraction_over_bound": over}}}
        if twin_max > TT_XF_MAX:
            result["reason"] = f"lit-textured-xf: max abs {twin_max:.6f} > {TT_XF_MAX} on column 0"
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"tt-xf: invalid run: {type(error).__name__}: {error}") from error


# The report-only pairs: (reference, candidate, the grid columns of the mask: specular-grid-sun's five, the textured grid's seven).
STATS = {"lit-features": ("lit-features-opaque", "lit-features-alpha1", (1, 2, 3, 4, 5)),
         "lit-textured": ("lit-textured-opaque", "lit-textured-alpha1", (0, 1, 2, 3, 4, 5, 6))}


def lit_stats(context, name, spec, folder):
    """Report-only LIT-1 statistics (decision 12: feature and textured scenes are measured and published, not gated)."""
    np, ref, compare, _ = _tools()
    folder = pathlib.Path(folder)
    try:
        reference_key, candidate_key, columns = STATS[name]
        images, problem = _bench_images(ref, folder, name, [reference_key, candidate_key])
        if problem:
            return _finish(folder, problem)
        reference, candidate = images[reference_key], images[candidate_key]
        if reference.shape != candidate.shape:
            raise ValueError("lit-stats: the captures differ in size")
        height, width = reference.shape[:2]
        thresholds = ref.load_thresholds()
        mask = compare.grid_mask(width, height, columns=columns)
        m = compare.lit1(candidate, reference, mask, thresholds)
        e, _ = ref.relative_error(candidate, reference, compare.erode(mask), thresholds["common"]["floor_fraction"])
        return _finish(folder, {"pass": not m["void"], **m, "mean": float(e.mean()) if e.size else 0.0, "report_only": True})
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"lit-stats: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"gltf-scene": gltf_scene, "vc-lit-pair": vc_lit_pair, "vc-unlit": vc_unlit, "tt-twin": tt_twin, "tt-xf": tt_xf, "lit-stats": lit_stats}
