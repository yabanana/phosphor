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
KEYS = {}
# f16-keys end
# The unlit cull captures (cull-classes and cull-mixed-overflow and their variants) run no preset-dependent pass (ticket 19, N2):
# `--family apple9` must give the native bytes.  The cull-lit captures keep the default (lit captures, as 13b's and 14a's).
for _name, _spec in KEYS.items():
    if _spec["scene"] is not None and _spec["scene"].startswith(("cull-classes", "cull-mixed-overflow")):
        _spec["preset_dependent"] = False

ACTIVATES = []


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


KINDS = {}
