"""F16 ticket 16 (runner side, brief 16b): the LIT-3 keys `gi-room@gi` and `gi-room@gi@rt` (diffuse GI irradiance on transparent lit
fragments) and the captures they need, with the three gi-room rigs of ticket 04's bench (`TransparencyValidation::giRoomScenarios()`).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  lit3-pair  LIT-3: `gi-room-alpha1` (blended, alpha 1, the DDGI lookup on the transparent fragments) against `gi-room-opaque` (the
             reference, the opaque DDGI lookup) on the roi of each of the three patches P1, P2, P3 (the pixels the patch silhouette fully
             covers, `tools/f16_lit_compare.py` `gi_room_patches`), the mean relative luminance error per patch against `gates.lit3`;
             the control `gi-normal` is the capture `...@gi@gi-normal` (--debug-transparency-corrupt gi-normal) judged the same way and
             must exceed the gate on P1.  The reference-noise rule (the ticket, RB6): the opaque capture with `--lighting-seed 2`
             against the one with seed 1 over the same rois must be below a third of the gate on every patch, else the key fails and
             names "raise --frames or --gi-rays".
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py and tools/f16_lit_compare.py are imported
inside the evaluator (an ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an
invalid run (RuntimeError, verdict 3).  No number appears in KEYS.  `gi-room-half` is ticket 19's lit OVF-1 rig (19 adds its keys).
"""
import json
import pathlib
import re
import sys

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

GI_EXTRA = ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]

# f16-keys begin
KEYS = {
    "gi-room-opaque@gi": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-opaque", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "gi-room-opaque@gi@seed2": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-opaque", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "2", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "gi-room-alpha1@gi": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-alpha1", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "gi-room-alpha1@gi@gi-normal": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-alpha1", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "gi-normal"]},
    "gi-room@gi": {"gate": "LIT-3", "kind": "lit3-pair", "owner": "16", "threshold": "lit3", "controls": ["gi-normal"], "scene": "gi-room-alpha1", "gated": True, "own_capture": False, "needs": ["gi-room-opaque@gi", "gi-room-opaque@gi@seed2", "gi-room-alpha1@gi", "gi-room-alpha1@gi@gi-normal"]},
    "gi-room-opaque@gi@rt": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-opaque", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--shadows", "rt"]},
    "gi-room-opaque@gi@rt@seed2": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-opaque", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "2", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--shadows", "rt"]},
    "gi-room-alpha1@gi@rt": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-alpha1", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--shadows", "rt"]},
    "gi-room-alpha1@gi@rt@gi-normal": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-alpha1", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "gi-normal", "--shadows", "rt"]},
    "gi-room@gi@rt": {"gate": "LIT-3", "kind": "lit3-pair", "owner": "16", "threshold": "lit3", "controls": ["gi-normal"], "scene": "gi-room-alpha1", "gated": True, "own_capture": False, "needs": ["gi-room-opaque@gi@rt", "gi-room-opaque@gi@rt@seed2", "gi-room-alpha1@gi@rt", "gi-room-alpha1@gi@rt@gi-normal"]},
    "gi-room-half@gi": {"gate": None, "kind": "support", "owner": "16", "threshold": None, "controls": [], "scene": "gi-room-half", "gated": False, "extra": ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
}
# f16-keys end

ACTIVATES = ["gi-room@gi", "gi-room@gi@rt", "pending:LIT-3:16"]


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
        import f16_lit_compare as compare
    except ImportError as error:
        raise RuntimeError(f"the lit kinds need numpy, tools/f16_reference.py and tools/f16_lit_compare.py ({error}); "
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


def lit3_pair(context, name, spec, folder):
    """LIT-3 (stub of brief 16b step 1)."""
    return {"pass": False, "reason": "stub", "controls": {}}


KINDS = {"lit3-pair": lit3_pair}
