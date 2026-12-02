"""F16 ticket 19 (runner side, brief 19b): the keys of the cull classes of the one transparent draw stream and the OVF-1 reruns of the
rigs of 14a, 14b and 15a.  Retires `pending:OVF-1:19` of tools/f16_keys/04.py and lands 04's row `cull-lit/normal-tex=1` (kind
`cull-lit-stats`); 04's placeholders `lit-grid-half/bg=1` (14a) and `vc-unlit-blend/bg=1` (14b) stay as their owners left them and the
`@ovf-bg` captures below replace them (brief 19b R3: a row of 04.py stays self-contained).  The lit OVF-1 reruns on the rigs of 15b, 16 and
17 are the placeholder `pending:OVF-1:19c` (a later runner brief, after those tickets and 44c).

Rigs: the cull rigs of ticket 04's bench (`TransparencyValidation::cullScenarios()`, ticket 19's engine side), 14a's `lit-grid-half`,
15a's `lit-shadow-half`, and the COLOR_0 plane documents ticket 14b's runner froze for this ticket (tools/f15_vertex_color_check.py
`scene_text`, ASSETS below, written by `python3 -I tools/f16_vc_assets.py --module 19` under build/f16-assets/19).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder with the same suffix):
  cull-blend     OIT-1 (`cull-classes`) and OIT-5 (`cull-mixed-overflow`) against tools/f16_reference.py over the `/bg=1` capture, with the
                 reference's edge band (the pixel centres closer than EDGE_GUARD_PX to a blended edge) excluded from the ROI instead of
                 refusing the snapshot and counted against the ROI fraction like the tie band (R1); controls: `submission-order` (the
                 reference composited in slot order, judged on the
                 pixels whose kept fragments come from two or more instances: the Q7 / Q8 overlap), `cull-mirrored` (the engine capture
                 with `--debug-transparency-corrupt cull-mirrored`); OIT-5 declares `unsorted` (reported, not gated).
  cull-lit-pair  LIT-1 (`cull-lit`) and its `--rt on --shadows rt` rerun (`cull-lit@rt`, threshold lit2): the blended alpha-1 capture
                 against the opaque capture on the three quads' mask eroded by one pixel (tools/f16_lit_compare.py `lit1`); every
                 further need is a control capture that must exceed the gate's max.
  cull-lit-stats the report-only statistics of 04's row `cull-lit/normal-tex=1` over STATS_CAPTURES (read by name: a row of 04.py
                 names no need outside 04.py): lit1 over the three quads, the mean of e over L1 and over L2,
                 and their difference (the L1-vs-L2 perturbed-normal symmetry).
  cull-toggle    ticket acceptance: `cull-classes/toggle=1` at frame 127 (Q5 double-sided) equals `cull-classes` and at frame 100
                 (single-sided) equals `cull-classes/q5-single=1` at frame 100, byte for byte; control `q5-present`: the frame-100
                 capture differs from `cull-classes`.
  ovf-lit        OVF-1, lit rigs: in a `--variant overflow` run, the forced-overflow capture against the meshlet capture of a run
                 without the variant (the folder suffix minus `@overflow`): mean |difference| <= ovf1.lit_mean_abs over the frame and over
                 each blended-object ROI (an 8-connected component of at least ROI_MIN_PIXELS pixels of the blended coverage of the rig's
                 meshlet snapshot, tools/f16_reference.py `analyse(..., allow_lit=True, edge_guard=False).count > 0`); the logs as 13b's
                 ovf-pair; control `overflow-opaque` must exceed the bound on a ROI; the background's own frame mean is reported.
  vc-asset       a glTF capture of this module's ASSETS: valid when its asset is the generator's current output and the log names the
                 corpus rig (14b's gltf-scene rule for 19's documents).
The unlit OVF-1 keys use 13b's `ovf-pair` kind (tools/f16_keys/13b.py).  Module level is stdlib only (plan mode runs without numpy);
numpy, tools/f16_reference.py, tools/f16_lit_compare.py and tools/f15_vertex_color_check.py are imported inside the evaluators (an
ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an invalid run (RuntimeError).
No number appears in KEYS.  The module is named after the ticket: the runner lets a module activate only keys whose owner is its stem.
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
ASSET_ROOT = "build/f16-assets/19"
DEFAULT_ROWS = 4             # K of decision 12 (the engine's four rows)
ROI_MIN_PIXELS = 256         # ovf-lit: the smallest connected component counted as a blended-object ROI (brief 19b R5)
OVERFLOW = "@overflow"
NOT_SERVED = "overflow skip not served"                                                     # 13a's warning (tools/f16_keys/13b.py)
CONTROL_LINE = "overflow skip not served (--debug-transparency-corrupt overflow-opaque)"   # 13a's control line (tools/f16_keys/13b.py)
CORPUS_LINE = "CORPUS_RIG: 1 instances"                                                     # testbench/scene_viewer.cpp:111-112 (14b)
# The captures of 04's row cull-lit/normal-tex=1, read by name (brief 19b R3: a row of 04.py names no need outside 04.py).
STATS_CAPTURES = ("cull-lit-opaque/normal-tex=1", "cull-lit-alpha1/normal-tex=1")

CULL_EXTRA = ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]
CULL_F100 = ["--frames", "128", "--capture-linear-frame", "100", "--export-reference-frame", "100"]
LIT_EXTRA = ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms",
             "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]
LIT_RT_EXTRA = ["--rt", "on", "--shadows", "rt"] + LIT_EXTRA

# key -> tools/f15_vertex_color_check.py `scene_text(case, alpha_mode, base_alpha, plane)` and its sha256 (frozen by brief 14b1 for ticket 19).
ASSETS = {
    "vc-unlit-blend/alpha=0.5": {"case": "unlit", "alpha_mode": "blend", "base_alpha": 0.5, "plane": True,
                                 "sha256": "2870cbe2f2f84848339014b07047e5c5975b543db63fc57b70a455e7a9c65650"},
    "vc-unlit-blend/alpha=0.5@overflow-opaque": {"case": "unlit", "alpha_mode": "blend", "base_alpha": 0.5, "plane": True,
                                                 "sha256": "2870cbe2f2f84848339014b07047e5c5975b543db63fc57b70a455e7a9c65650"},
    "vc-unlit-blend/bg=1@ovf-bg": {"case": "unlit", "alpha_mode": None, "base_alpha": None, "plane": False,
                                   "sha256": "b39067bf3ee2af3c5714a43044dc5a94bf44884f4e07f0fc9d61855f4cc298b4"},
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
    # --- OIT-1 on cull-classes: Q1..Q8 and the cube against the reference over cull-classes/bg=1 ------------------------------------------
    "cull-classes": {"gate": "OIT-1", "kind": "cull-blend", "owner": "19", "threshold": "oit1", "controls": ["submission-order", "cull-mirrored"], "scene": "cull-classes", "gated": True, "extra": CULL_EXTRA, "needs": ["cull-classes/bg=1", "cull-classes@cull-mirrored"]},
    "cull-classes/bg=1": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-classes/bg=1", "gated": False, "extra": CULL_EXTRA},
    "cull-classes@cull-mirrored": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-classes", "gated": False, "extra": CULL_EXTRA + ["--debug-transparency-corrupt", "cull-mirrored"]},
    # --- OIT-5 on cull-mixed-overflow (meshlet path, sorted submission); unsorted declared ----------------------------------------------
    "cull-mixed-overflow": {"gate": "OIT-5", "kind": "cull-blend", "owner": "19", "threshold": "oit5", "controls": ["cull-mirrored"], "scene": "cull-mixed-overflow", "gated": True, "extra": CULL_EXTRA, "needs": ["cull-mixed-overflow/bg=1", "cull-mixed-overflow@cull-mirrored", "cull-mixed-overflow@unsorted"]},
    "cull-mixed-overflow/bg=1": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-mixed-overflow/bg=1", "gated": False, "extra": CULL_EXTRA},
    "cull-mixed-overflow@cull-mirrored": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-mixed-overflow", "gated": False, "extra": CULL_EXTRA + ["--debug-transparency-corrupt", "cull-mirrored"]},
    "cull-mixed-overflow@unsorted": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-mixed-overflow", "gated": False, "extra": CULL_EXTRA + ["--debug-transparency-corrupt", "unsorted"]},
    # --- LIT-1 on cull-lit (untextured): alpha 1 against the opaque path; the --rt on --shadows rt rerun (LIT-2 thresholds) -------------
    "cull-lit": {"gate": "LIT-1", "kind": "cull-lit-pair", "owner": "19", "threshold": "lit1", "controls": ["sun", "cull-mirrored"], "scene": "cull-lit-alpha1", "gated": True, "own_capture": False, "needs": ["cull-lit-opaque", "cull-lit-alpha1", "cull-lit-alpha1@sun", "cull-lit-alpha1@cull-mirrored"]},
    "cull-lit-opaque": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-opaque", "gated": False, "extra": LIT_EXTRA},
    "cull-lit-alpha1": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-alpha1", "gated": False, "extra": LIT_EXTRA},
    "cull-lit-alpha1@sun": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-alpha1", "gated": False, "extra": LIT_EXTRA + ["--debug-transparency-corrupt", "sun"]},
    "cull-lit-alpha1@cull-mirrored": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-alpha1", "gated": False, "extra": LIT_EXTRA + ["--debug-transparency-corrupt", "cull-mirrored"]},
    "cull-lit@rt": {"gate": None, "kind": "cull-lit-pair", "owner": "19", "threshold": "lit2", "controls": ["sun"], "scene": "cull-lit-alpha1", "gated": True, "own_capture": False, "needs": ["cull-lit-opaque@rt", "cull-lit-alpha1@rt", "cull-lit-alpha1@rt@sun"]},
    "cull-lit-opaque@rt": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-opaque", "gated": False, "extra": LIT_RT_EXTRA},
    "cull-lit-alpha1@rt": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-alpha1", "gated": False, "extra": LIT_RT_EXTRA},
    "cull-lit-alpha1@rt@sun": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-alpha1", "gated": False, "extra": LIT_RT_EXTRA + ["--debug-transparency-corrupt", "sun"]},
    # --- ticket acceptance: the normal-textured statistics (04's row cull-lit/normal-tex=1 consumes these) and the toggle ----------------
    "cull-lit-opaque/normal-tex=1": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-opaque/normal-tex=1", "gated": False, "extra": LIT_EXTRA},
    "cull-lit-alpha1/normal-tex=1": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-lit-alpha1/normal-tex=1", "gated": False, "extra": LIT_EXTRA},
    "cull-toggle": {"gate": None, "kind": "cull-toggle", "owner": "19", "threshold": None, "controls": ["q5-present"], "scene": "cull-classes/toggle=1", "gated": True, "own_capture": False, "needs": ["cull-classes/toggle=1", "cull-classes", "cull-classes/toggle=1@f100", "cull-classes/q5-single=1@f100"]},
    "cull-classes/toggle=1": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-classes/toggle=1", "gated": False, "extra": CULL_EXTRA},
    "cull-classes/toggle=1@f100": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-classes/toggle=1", "gated": False, "extra": CULL_F100},
    "cull-classes/q5-single=1@f100": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-classes/q5-single=1", "gated": False, "extra": CULL_F100},
    # --- OVF-1, unlit rigs (13b's ovf-pair kind): cull-classes and 14b's vc-unlit-blend/alpha=0.5 ---------------------------------------
    "cull-classes@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "19", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "cull-classes", "gated": True, "own_capture": False, "needs": ["cull-classes", "cull-classes@overflow-opaque", "cull-classes/bg=1"]},
    "cull-classes@overflow-opaque": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "cull-classes", "gated": False, "extra": CULL_EXTRA + ["--debug-transparency-corrupt", "overflow-opaque"]},
    "vc-unlit-blend/alpha=0.5@ovf": {"gate": "OVF-1", "kind": "ovf-pair", "owner": "19", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": None, "gated": True, "own_capture": False, "needs": ["vc-unlit-blend/alpha=0.5", "vc-unlit-blend/alpha=0.5@overflow-opaque", "vc-unlit-blend/bg=1@ovf-bg"]},
    "vc-unlit-blend/alpha=0.5": {"gate": None, "kind": "vc-asset", "owner": "19", "threshold": None, "controls": [], "scene": "vc-unlit-blend", "gated": False, "extra": gltf_extra("vc-unlit-blend/alpha=0.5"), "omit": ["--material-scenario"]},
    "vc-unlit-blend/alpha=0.5@overflow-opaque": {"gate": None, "kind": "vc-asset", "owner": "19", "threshold": None, "controls": [], "scene": "vc-unlit-blend", "gated": False, "extra": gltf_extra("vc-unlit-blend/alpha=0.5@overflow-opaque", "--debug-transparency-corrupt", "overflow-opaque"), "omit": ["--material-scenario"]},
    "vc-unlit-blend/bg=1@ovf-bg": {"gate": None, "kind": "vc-asset", "owner": "19", "threshold": None, "controls": [], "scene": "vc-unlit-blend", "gated": False, "extra": gltf_extra("vc-unlit-blend/bg=1@ovf-bg"), "omit": ["--material-scenario"]},
    # --- OVF-1, lit rigs (mean abs <= ovf1.lit_mean_abs over the frame and each blended-object ROI): 14a's and 15a's -----------------------
    "lit-grid-half@ovf": {"gate": "OVF-1", "kind": "ovf-lit", "owner": "19", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "lit-grid-half", "gated": True, "own_capture": False, "needs": ["lit-grid-half", "lit-grid-half@overflow-opaque", "lit-grid-half/bg=1@ovf-bg"]},
    "lit-grid-half@overflow-opaque": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "lit-grid-half", "gated": False, "extra": LIT_EXTRA + ["--debug-transparency-corrupt", "overflow-opaque"]},
    "lit-grid-half/bg=1@ovf-bg": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "lit-grid-half/bg=1", "gated": False, "extra": LIT_EXTRA},
    "lit-shadow-half@rt@ovf": {"gate": "OVF-1", "kind": "ovf-lit", "owner": "19", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "lit-shadow-half", "gated": True, "own_capture": False, "needs": ["lit-shadow-half@rt", "lit-shadow-half@rt@overflow-opaque", "lit-shadow-half/bg=1@rt"]},
    "lit-shadow-half@rt@overflow-opaque": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "lit-shadow-half", "gated": False, "extra": LIT_RT_EXTRA + ["--debug-transparency-corrupt", "overflow-opaque"]},
    "lit-shadow-half/bg=1@rt": {"gate": None, "kind": "support", "owner": "19", "threshold": None, "controls": [], "scene": "lit-shadow-half/bg=1", "gated": False, "extra": LIT_RT_EXTRA},
    # --- the lit OVF-1 reruns on the rigs of 15b (lit-shadow-half@csm), 16 (gi-room/alpha=0.5) and 17 (fog-pane): a later runner brief --------
    "pending:OVF-1:19c": {"gate": "OVF-1", "kind": "pending", "owner": "19c", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": None, "gated": True},
}
# f16-keys end
# The unlit cull captures (cull-classes and cull-mixed-overflow and their variants) run no preset-dependent pass (ticket 19, N2):
# `--family apple9` must give the native bytes.  The cull-lit captures keep the default (lit captures, as 13b's and 14a's).
for _name, _spec in KEYS.items():
    if _spec["scene"] is not None and _spec["scene"].startswith(("cull-classes", "cull-mixed-overflow")):
        _spec["preset_dependent"] = False

ACTIVATES = ["pending:OVF-1:19", "cull-classes", "cull-mixed-overflow", "cull-lit", "cull-lit@rt", "cull-lit/normal-tex=1", "cull-toggle",
             "cull-classes@ovf", "vc-unlit-blend/alpha=0.5@ovf", "vc-unlit-blend/alpha=0.5", "vc-unlit-blend/alpha=0.5@overflow-opaque",
             "vc-unlit-blend/bg=1@ovf-bg", "lit-grid-half@ovf", "lit-shadow-half@rt@ovf"]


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
    except ImportError as error:
        raise RuntimeError(f"the 19 kinds need numpy, tools/f16_reference.py and tools/f16_lit_compare.py ({error}); "
                           f"run the runner as: {UV_COMMAND}") from error
    return np, ref, compare


def _finish(folder, result):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _missing(path, key):
    return {"pass": False, "reason": f"missing {path}: select {key}", "controls": {}}


PFM_HEADER = re.compile(rb"PF\s+(\d+)\s+(\d+)\s+(\S+)\s")  # tools/f16_keys/13b.py:23
CULL_LIT_CENTRES = (-2.0, 0.0, 2.0)  # x of L1, L2, L3: 1.5 m squares centred (x, 1.2, 0) (engine: CullLitSide / CullQuadY, brief 19)
CULL_LIT_HALF = 0.75                 # half of CullLitSide (src/testbench/transparency_validation.h)


def _invalid(kind, error):
    return RuntimeError(f"{kind}: invalid run: {type(error).__name__}: {error}")


def _first_missing(folder, wanted):
    """The failing result (written) for the first `(path, key)` of `wanted` that is not a file; None when every file is there."""
    for path, key in wanted:
        if not pathlib.Path(path).is_file():
            return _finish(folder, _missing(path, key))
    return None


def _need_ending(spec, suffix):
    """The need of `spec` whose name ends with `@<suffix>` (a control capture), None when there is none."""
    return next((need for need in spec["needs"] if need.endswith("@" + suffix)), None)


def _report_rows_problem(folder):
    """05's rule (tools/f16_keys/05.py): the rows the capture's report names, when they are not the reference's K; else None."""
    path = pathlib.Path(folder) / "report.json"
    if not path.is_file():
        return None
    rows = (json.loads(path.read_text()).get("transparency") or {}).get("rows")
    return None if rows is None or rows == DEFAULT_ROWS else rows


def _judge(np, ref, image, reference, mask, floor_fraction):
    """(p99, max) of the relative luminance error of `image` against `reference` on `mask` ((0, 0) for an empty mask)."""
    e, _ = ref.relative_error(image, reference, mask, floor_fraction)
    return (float(np.percentile(e, 99)) if e.size else 0.0), (float(e.max()) if e.size else 0.0)


# --- cull-blend: OIT-1 on cull-classes, OIT-5 on cull-mixed-overflow ------------------------------------------------------------------
def cull_blend(context, name, spec, folder):
    """The engine against tools/f16_reference.py over the `/bg=1` capture; the reference's edge band leaves the ROI (brief 19b R1)."""
    np, ref, _ = _tools()
    folder = pathlib.Path(folder)
    background_key = spec["needs"][0]
    background = sibling(folder, name, background_key) / "engine.pfm"
    mirrored_key = _need_ending(spec, "cull-mirrored") if "cull-mirrored" in spec["controls"] else None
    unsorted_key = _need_ending(spec, "unsorted")
    wanted = [(folder / "engine.pfm", name), (folder / "snapshot" / "scene.json", name), (background, background_key)]
    wanted += [(sibling(folder, name, key) / "engine.pfm", key) for key in (mirrored_key, unsorted_key) if key]
    missing = _first_missing(folder, wanted)
    if missing is not None:
        return missing
    try:
        if spec["gate"] not in ("OIT-1", "OIT-5"):
            raise ValueError(f"no evaluation for gate {spec['gate']!r} (key {name!r})")
        oit1 = spec["gate"] == "OIT-1"
        thresholds = ref.load_thresholds()
        gate, common = thresholds["gates"][spec["threshold"]], thresholds["common"]
        snapshot = ref.read_snapshot(folder / "snapshot")
        result = ref.blend(snapshot, ref.read_pfm(background), rows=DEFAULT_ROWS,
                           controls=[c for c in spec["controls"] if c in ref.IMAGE_CONTROLS], edge_guard=False)
        ref.write_blend(result, folder / "reference")
        band = ref.edge_band(snapshot)
        analysis = result.analysis
        count, tie = analysis.count, analysis.tie
        domain = ((count >= 1) & (count <= DEFAULT_ROWS)) if oit1 else (count > DEFAULT_ROWS)
        roi = domain & ~tie & ~band  # review F5: the band counts against the ROI fraction exactly as the tie band does
        engine = ref.read_pfm(folder / "engine.pfm")
        if engine.shape != result.image.shape:
            raise ValueError(f"the engine capture is {engine.shape[1]}x{engine.shape[0]}, the snapshot camera {analysis.width}x{analysis.height}")
        floor_fraction = common["floor_fraction"]
        domain_pixels, roi_pixels = int(domain.sum()), int(roi.sum())
        fraction = roi_pixels / domain_pixels if domain_pixels else 0.0
        void = domain_pixels == 0 or fraction < float(common["roi_min_fraction"])
        e, floor = ref.relative_error(engine, result.image, roi, floor_fraction)
        p99, maximum = (float(np.percentile(e, 99)) if e.size else 0.0), (float(e.max()) if e.size else 0.0)
        out = {"domain_pixels": domain_pixels, "roi_pixels": roi_pixels, "band_pixels": int((band & domain).sum()),
               "tie_pixels_in_domain": int((tie & domain).sum()), "roi_fraction": float(fraction), "void": bool(void),
               "floor": float(floor), "p99": p99, "max": maximum, "controls": {}}
        rows = None if oit1 else _report_rows_problem(folder)
        if oit1:
            within = p99 <= float(gate["p99"]) and maximum <= float(gate["max"])
        else:
            within = p99 <= float(gate["p99"]) and rows is None
        out["pass"] = bool(within and not void)
        if void:
            out["reason"] = (f"void: the ROI keeps {fraction:.4f} of the {domain_pixels} domain pixels (band {out['band_pixels']}, tie "
                             f"{out['tie_pixels_in_domain']}), below roi_min_fraction {common['roi_min_fraction']}")
        elif rows is not None:
            out["report_rows"] = int(rows)
            out["reason"] = f"rows: the report names {rows} rows, the reference models {DEFAULT_ROWS}"
        elif not within:
            out["reason"] = f"{spec['gate']}: p99 {p99:.6f} (gate {gate['p99']}), max {maximum:.6f}" + (f" (gate {gate['max']})" if oit1 else "")
        if "submission-order" in result.controls:  # R2: judged on the pixels whose kept fragments come from two or more instances
            table = analysis.table
            pixels = analysis.width * analysis.height
            pix, slot = table["pix"].astype(np.int64), table["slot"].astype(np.int64)
            low = np.full(pixels, np.iinfo(np.int64).max, dtype=np.int64)
            high = np.full(pixels, -1, dtype=np.int64)
            np.minimum.at(low, pix, slot)
            np.maximum.at(high, pix, slot)
            multi = (low < high).reshape(analysis.height, analysis.width)
            control_p99, control_max = _judge(np, ref, result.controls["submission-order"], result.image, roi & multi, floor_fraction)
            out["multi_slot_pixels"] = int(multi.sum())
            out["controls"]["submission-order"] = {"fails_gate": bool(control_max > float(gate["max"])), "max": control_max,
                                                   "p99": control_p99, "pixels": int((roi & multi).sum())}
        if mirrored_key:  # the engine capture of the control, judged on the ROI only (R12: never on a culled quad's footprint)
            mirrored = ref.read_pfm(sibling(folder, name, mirrored_key) / "engine.pfm")
            if mirrored.shape != result.image.shape:
                raise ValueError("the cull-mirrored capture differs in size from the reference")
            control_p99, control_max = _judge(np, ref, mirrored, result.image, roi, floor_fraction)
            fails = control_max > float(gate["max"]) if oit1 else control_p99 > float(gate["p99"])
            out["controls"]["cull-mirrored"] = {"fails_gate": bool(fails), "max": control_max, "p99": control_p99}
        if unsorted_key:  # OIT-5's declared control: reported, never part of `pass`
            unsorted = ref.read_pfm(sibling(folder, name, unsorted_key) / "engine.pfm")
            if unsorted.shape != result.image.shape:
                raise ValueError("the unsorted capture differs in size from the reference")
            control_p99, control_max = _judge(np, ref, unsorted, result.image, roi, floor_fraction)
            out["declared"] = {"unsorted": {"p99": control_p99, "max": control_max, "roi_pixels": roi_pixels}}
        return _finish(folder, out)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise _invalid("cull-blend", error) from error


# --- cull-lit-pair and cull-lit-stats: LIT-1 on the three quads of the cull-lit rigs --------------------------------------------------
def cull_lit_mask(width, height, centres=CULL_LIT_CENTRES):
    """True where the ray through the pixel centre meets z = 0 inside one of the 1.5 m squares centred (x, 1.2, 0), x in `centres`, seen
    from the cull-lit camera (0, 1.2, 5) -> (0, 1.2, 0), fovY 60 degrees (tools/f16_lit_compare.py `_directions`: the ray (sx, sy, -1)
    meets z = 0 at (5 sx, 1.2 + 5 sy))."""
    np, _, compare = _tools()
    sx, sy = compare._directions(width, height)
    mask = np.zeros((height, width), dtype=bool)
    inside_rows = np.abs(5.0 * sy) <= CULL_LIT_HALF
    for centre in centres:
        mask |= (np.abs(5.0 * sx - centre) <= CULL_LIT_HALF) & inside_rows
    return mask


def cull_lit_pair(context, name, spec, folder):
    """LIT-1 (`cull-lit`) and its --rt on rerun (`cull-lit@rt`): needs = [opaque, alpha 1, one control capture per control, in order]."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    needs = list(spec["needs"])
    paths = {need: sibling(folder, name, need) / "engine.pfm" for need in needs}
    missing = _first_missing(folder, [(paths[need], need) for need in needs])
    if missing is not None:
        return missing
    try:
        if len(needs) - 2 != len(spec["controls"]):
            raise ValueError(f"{len(spec['controls'])} controls but {len(needs) - 2} control captures among the needs of {name!r}")
        images = {need: ref.read_pfm(paths[need]) for need in needs}
        reference, candidate = images[needs[0]], images[needs[1]]
        for need in needs:
            if images[need].shape != reference.shape:
                raise ValueError(f"the captures differ in size ({need}: {images[need].shape[1]}x{images[need].shape[0]}, "
                                 f"{needs[0]}: {reference.shape[1]}x{reference.shape[0]})")
        height, width = reference.shape[:2]
        mask = cull_lit_mask(width, height)
        thresholds = ref.load_thresholds()
        gate = thresholds["gates"][spec["threshold"]]
        m = compare.lit1(candidate, reference, mask, thresholds)
        passed = (not m["void"]) and m["p99"] <= float(gate["p99"]) and m["max"] <= float(gate["max"])
        controls = {}
        for control, need in zip(spec["controls"], needs[2:]):
            c = compare.lit1(images[need], reference, mask, thresholds)
            controls[control] = {"fails_gate": bool(c["max"] > float(gate["max"])), "max": c["max"], "p99": c["p99"]}
        result = {"pass": bool(passed), **m, "controls": controls}
        if not passed:
            result["reason"] = (f"{spec['gate'] or 'LIT-2'}: p99 {m['p99']:.6f} (gate {gate['p99']}), max {m['max']:.6f} (gate {gate['max']}), "
                                f"kept fraction {m['kept_fraction']:.4f}" + (" (void)" if m["void"] else ""))
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise _invalid("cull-lit-pair", error) from error


def cull_lit_stats(context, name, spec, folder):
    """Report-only (04's row cull-lit/normal-tex=1): lit1 over the three quads, the mean of e, the means over L1 and L2 and their difference."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    paths = {key: sibling(folder, name, key) / "engine.pfm" for key in STATS_CAPTURES}
    missing = _first_missing(folder, [(paths[key], key) for key in STATS_CAPTURES])
    if missing is not None:
        return missing
    try:
        reference, candidate = (ref.read_pfm(paths[key]) for key in STATS_CAPTURES)
        if reference.shape != candidate.shape:
            raise ValueError("the captures differ in size")
        height, width = reference.shape[:2]
        thresholds = ref.load_thresholds()
        mask = cull_lit_mask(width, height)
        m = compare.lit1(candidate, reference, mask, thresholds)
        roi = compare.erode(mask)
        e, _ = ref.relative_error(candidate, reference, roi, thresholds["common"]["floor_fraction"])
        error_image = np.zeros((height, width), dtype=np.float64)
        error_image[roi] = e  # the eroded squares are subsets of roi: the three squares are apart
        means = {}
        for label, centre in (("l1", CULL_LIT_CENTRES[0]), ("l2", CULL_LIT_CENTRES[1])):
            square = compare.erode(cull_lit_mask(width, height, (centre,)))
            means[label] = float(error_image[square].mean()) if square.any() else 0.0
        result = {"pass": not m["void"], **m, "mean": float(e.mean()) if e.size else 0.0, "mean_l1": means["l1"], "mean_l2": means["l2"],
                  "symmetry": abs(means["l2"] - means["l1"]), "report_only": True}
        if m["void"]:
            result["reason"] = f"void: the eroded mask keeps {m['kept_fraction']:.4f} of the quads"
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise _invalid("cull-lit-stats", error) from error


# --- cull-toggle: the ticket's runtime activation acceptance ---------------------------------------------------------------------------
def _payload(path):
    """((width, height), the pixel bytes) of a colour PFM (a stdlib copy of tools/f16_keys/13b.py `_payload`)."""
    raw = pathlib.Path(path).read_bytes()
    match = PFM_HEADER.match(raw)
    if not match:
        raise ValueError(f"{path}: not a colour PFM")
    width, height = int(match.group(1)), int(match.group(2))
    data = raw[match.end():]
    if len(data) != width * height * 12:
        raise ValueError(f"{path}: PFM payload is {len(data)} bytes, expected {width * height * 12}")
    return (width, height), data


def byte_compare(a, b):
    """{"equal", "differing_pixels" (12-byte pixel records that differ; None when the sizes differ), "size"} (13b's `compare`)."""
    size_a, data_a = _payload(a)
    size_b, data_b = _payload(b)
    if size_a != size_b:
        return {"equal": False, "differing_pixels": None, "size": None}
    differing = sum(1 for at in range(0, len(data_a), 12) if data_a[at:at + 12] != data_b[at:at + 12])
    return {"equal": differing == 0, "differing_pixels": differing, "size": list(size_a)}


def cull_toggle(context, name, spec, folder):
    """needs = [toggle at 127, cull-classes, toggle at 100, q5-single at 100]: Q5 double-sided at frame 127 and single-sided at frame 100."""
    folder = pathlib.Path(folder)
    toggle_127, plain, toggle_100, single_100 = spec["needs"]
    paths = {key: sibling(folder, name, key) / "engine.pfm" for key in spec["needs"]}
    missing = _first_missing(folder, [(paths[key], key) for key in spec["needs"]])
    if missing is not None:
        return missing
    try:
        at_127 = byte_compare(paths[toggle_127], paths[plain])
        at_100 = byte_compare(paths[toggle_100], paths[single_100])
        present = byte_compare(paths[toggle_100], paths[plain])
        if None in (at_127["size"], at_100["size"], present["size"]):
            raise ValueError("the toggle captures differ in size")
        passed = at_127["equal"] and at_100["equal"]
        result = {"pass": bool(passed), "toggle_vs_plain": at_127, "f100_vs_single": at_100, "f100_vs_plain": present,
                  "controls": {"q5-present": {"fails_gate": not present["equal"], "differing_pixels": present["differing_pixels"]}}}
        if not at_127["equal"]:
            result["reason"] = f"frame 127 (Q5 double-sided) differs from cull-classes on {at_127['differing_pixels']} pixels"
        elif not at_100["equal"]:
            result["reason"] = f"frame 100 (Q5 single-sided) differs from the single-sided twin on {at_100['differing_pixels']} pixels"
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise _invalid("cull-toggle", error) from error


# --- ovf-lit: OVF-1 on the lit rigs ----------------------------------------------------------------------------------------------------
def _components(np, mask, minimum):
    """The 8-connected components of `mask` with at least `minimum` pixels, as bool images in reading order of their first pixel; labelled
    by label propagation (start from the flat index, repeat label = min(label, 8 neighbours' labels) over the mask until nothing changes,
    at most height * width rounds)."""
    height, width = mask.shape
    sentinel = height * width
    label = np.where(mask, np.arange(sentinel, dtype=np.int32).reshape(height, width), np.int32(sentinel))
    for _ in range(sentinel):
        padded = np.pad(label, 1, constant_values=sentinel)
        best = label
        for dy in range(3):
            for dx in range(3):
                best = np.minimum(best, padded[dy:dy + height, dx:dx + width])
        best = np.where(mask, best, np.int32(sentinel))
        if np.array_equal(best, label):
            break
        label = best
    ids, sizes = np.unique(label[mask], return_counts=True)
    return [label == i for i, size in zip(ids, sizes) if size >= minimum]


def ovf_lit(context, name, spec, folder):
    """The forced-overflow capture against the meshlet capture of a run without the variant: mean |difference| over the frame and over
    each blended-object ROI <= ovf1.lit_mean_abs; the logs as 13b's ovf-pair; control overflow-opaque must exceed the bound on a ROI."""
    folder = pathlib.Path(folder)
    if context.get("variant") != "overflow":
        return _finish(folder, {"pass": False, "controls": {},
                                "reason": "an ovf-lit key is evaluated in a --variant overflow run (its meshlet captures come from a run "
                                          "without the variant into the same --out)"})
    np, ref, _ = _tools()
    suffix = folder.name[len(sanitize(name)):]
    plain = suffix.replace(OVERFLOW, "", 1)
    rig, control_key, background = spec["needs"]
    control_name = spec["controls"][0]

    def where(key, folder_suffix, *parts):
        return folder.parent.joinpath(sanitize(key) + folder_suffix, *parts)

    wanted = [("rig, forced overflow", rig, suffix, ("engine.pfm",)), ("rig, forced overflow", rig, suffix, ("engine.log",)),
              ("rig, meshlet", rig, plain, ("engine.pfm",)), ("rig, meshlet", rig, plain, ("snapshot", "scene.json")),
              ("control, forced overflow", control_key, suffix, ("engine.pfm",)),
              ("control, forced overflow", control_key, suffix, ("engine.log",)),
              ("background, forced overflow", background, suffix, ("engine.pfm",)),
              ("background, meshlet", background, plain, ("engine.pfm",))]
    for label, key, folder_suffix, parts in wanted:
        path = where(key, folder_suffix, *parts)
        if not path.is_file():
            note = "" if folder_suffix == suffix else " in a run without --variant overflow"
            return _finish(folder, {"pass": False, "controls": {}, "reason": f"missing {path} ({label}): select {key}{note}"})

    def read(key, folder_suffix):
        return ref.read_pfm(where(key, folder_suffix, "engine.pfm"))

    try:
        not_served = NOT_SERVED in where(rig, suffix, "engine.log").read_text(errors="replace")
        control_ran = (control_name != "overflow-opaque" or
                       CONTROL_LINE in where(control_key, suffix, "engine.log").read_text(errors="replace"))
        forced, meshlet = read(rig, suffix), read(rig, plain)
        control = read(control_key, suffix)
        background_forced, background_meshlet = read(background, suffix), read(background, plain)
        for image in (meshlet, control, background_forced, background_meshlet):
            if image.shape != forced.shape:
                raise ValueError("the captures of one rig differ in size")
        snapshot = ref.read_snapshot(where(rig, plain, "snapshot"))
        camera = snapshot["camera"]
        if (int(camera["height"]), int(camera["width"])) != forced.shape[:2]:
            raise ValueError(f"the snapshot camera is {camera['width']}x{camera['height']}, the captures {forced.shape[1]}x{forced.shape[0]}")
        cover = ref.analyse(snapshot, allow_lit=True, edge_guard=False).count > 0
        rois = _components(np, cover, ROI_MIN_PIXELS)
        bound = float(ref.load_thresholds()["gates"][spec["threshold"]]["lit_mean_abs"])
        difference = np.abs(forced.astype(np.float64) - meshlet.astype(np.float64))
        control_difference = np.abs(control.astype(np.float64) - meshlet.astype(np.float64))
        frame = float(difference.mean())
        roi_means = [float(difference[roi].mean()) for roi in rois]
        control_means = [float(control_difference[roi].mean()) for roi in rois]
        largest = max(control_means) if control_means else 0.0
        out = {"frame_mean_abs": frame, "roi_count": len(rois), "roi_pixels": [int(roi.sum()) for roi in rois], "roi_mean_abs": roi_means,
               "cover_pixels": int(cover.sum()), "control_roi_mean_abs": control_means, "lit_mean_abs": bound,
               "background_frame_mean_abs": float(np.abs(background_forced.astype(np.float64) - background_meshlet.astype(np.float64)).mean()),
               "not_served": bool(not_served), "control_ran": bool(control_ran),
               "controls": {control_name: {"fails_gate": bool(control_ran and largest > bound), "max_roi_mean_abs": largest}}}
        out["pass"] = bool(rois) and frame <= bound and all(mean <= bound for mean in roi_means)
        if not_served:
            out["pass"] = False
            out["reason"] = f"the forced-overflow capture of the rig logs {NOT_SERVED!r}: an opaque overflow pass served a base pipeline (not the indexed path)"
        elif not control_ran:
            out["pass"] = False
            out["reason"] = (f"control: {where(control_key, suffix, 'engine.log')} has no line {CONTROL_LINE!r} "
                             "(the control capture did not run the control)")
        elif not rois:
            out["reason"] = f"no blended-object ROI: no connected component of at least {ROI_MIN_PIXELS} pixels in the rig's coverage"
        elif not out["pass"]:
            out["reason"] = (f"mean abs {frame:.6f} over the frame, {', '.join(f'{mean:.6f}' for mean in roi_means)} over the ROIs "
                             f"(bound {bound})")
        return _finish(folder, out)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise _invalid("ovf-lit", error) from error


# --- vc-asset: the glTF captures of this module ----------------------------------------------------------------------------------------
def asset_problem(vc, name, capture_folder):
    """None when the key's asset is the generator's current output and its log names the corpus rig; else the reason (14b's rule)."""
    spec = ASSETS.get(name)
    if spec is None:
        return f"{name} has no asset"
    asset = ASSET_BASE / asset_path(name)
    if not asset.is_file():
        return f"missing asset {asset}: run python3 -I tools/f16_vc_assets.py --module 19"
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    expected = hashlib.sha256(vc.scene_text(spec["case"], spec["alpha_mode"], spec["base_alpha"], spec["plane"]).encode()).hexdigest()
    if digest != spec["sha256"] or digest != expected:
        return f"stale asset {asset}: run python3 -I tools/f16_vc_assets.py --module 19"
    log = pathlib.Path(capture_folder) / "engine.log"
    if not log.is_file():
        return f"missing {log}: select {name}"
    if CORPUS_LINE not in log.read_text(errors="replace"):  # testbench/scene_viewer.cpp:111-112
        return f"{log} names no corpus rig of one instance (the glTF was not loaded)"
    return None


def vc_asset(context, name, spec, folder):
    """A glTF capture of ASSETS: functional validity (the runner checked the exit status) plus the asset and the corpus-rig line."""
    try:
        tools = str(TOOLS)
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import f15_vertex_color_check as vc
    except ImportError as error:
        raise RuntimeError(f"the vc-asset kind needs tools/f15_vertex_color_check.py and its imports ({error}); "
                           f"run the runner as: {UV_COMMAND}") from error
    try:
        problem = asset_problem(vc, name, folder)
        result = {"pass": problem is None, "asset": asset_path(name)}
        if problem:
            result["reason"] = problem
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise _invalid("vc-asset", error) from error


KINDS = {"cull-blend": cull_blend, "cull-lit-pair": cull_lit_pair, "cull-lit-stats": cull_lit_stats, "cull-toggle": cull_toggle,
         "ovf-lit": ovf_lit, "vc-asset": vc_asset}
