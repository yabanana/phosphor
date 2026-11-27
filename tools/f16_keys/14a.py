"""F16 ticket 14a (runner side, brief 14a1): the LIT-1 key and the light-limit key of the lit blended surfaces, with the seven
lit rigs of ticket 04's bench (`TransparencyValidation::litScenarios()`).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  lit-pair   LIT-1: `lit-grid-alpha1` (blended, alpha 1) against `lit-grid-opaque` (the reference) on the 1-pixel eroded sphere
             mask, p99 / max of the relative luminance error against `gates.lit1`; the control `sun` is the capture
             `lit-grid-alpha1@sun` (--debug-transparency-corrupt sun) judged the same way and must exceed the gate.
  lit-limit  twelve lights in the scene == the eight-light reference, bit for bit on the pane (the engine keeps the eight nearest);
             the control `7ref` (seven lights) must differ.
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py and tools/f16_lit_compare.py are imported
inside the evaluators (an ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an
invalid run (RuntimeError, verdict 3).  No number appears in KEYS.  `lit-grid-half` is ticket 19's lit OVF-1 rig (19 adds its key).
"""
import json
import pathlib
import re
import sys

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

LIT_EXTRA = ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]

# f16-keys begin
KEYS = {
    "lit-grid-opaque": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-opaque", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-grid-alpha1": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-alpha1", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-grid-alpha1@sun": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-alpha1", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "sun"]},
    "lit-grid": {"gate": "LIT-1", "kind": "lit-pair", "owner": "14a", "threshold": "lit1", "controls": ["sun"], "scene": "lit-grid-alpha1", "gated": True, "own_capture": False, "needs": ["lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun"]},
    "lit-limit-12": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-limit-12", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit-8ref": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-limit-8ref", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit-7ref": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-limit-7ref", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit": {"gate": None, "kind": "lit-limit", "owner": "14a", "threshold": None, "controls": ["7ref"], "scene": "lit-limit-12", "gated": True, "own_capture": False, "needs": ["lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"]},
    "lit-grid-half": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-half", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
}
# f16-keys end

ACTIVATES = ["lit-grid", "lit-limit", "pending:LIT-1:14a"]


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


def lit_pair(context, name, spec, folder):
    """LIT-1: the blended alpha-1 grid against the opaque grid (reference) on the eroded sphere mask; the `sun` control capture
    (the sun left out of the transparent light list) must exceed the gate."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        images, problem = _load(ref, folder, name, ["lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun"])
        if problem:
            return _finish(folder, problem)
        reference, candidate, control = (images["lit-grid-opaque"], images["lit-grid-alpha1"], images["lit-grid-alpha1@sun"])
        if not (reference.shape == candidate.shape == control.shape):
            raise ValueError(f"lit-pair: the captures differ in size ({reference.shape}, {candidate.shape}, {control.shape})")
        height, width = reference.shape[:2]
        thresholds = ref.load_thresholds()
        mask = compare.grid_mask(width, height)
        m = compare.lit1(candidate, reference, mask, thresholds)
        g = thresholds["gates"][spec["threshold"]]
        passed = (not m["void"]) and m["p99"] <= g["p99"] and m["max"] <= g["max"]
        c = compare.lit1(control, reference, mask, thresholds)
        result = {"pass": bool(passed), **m, "controls": {"sun": {"fails_gate": bool(c["max"] > g["max"]), "max": c["max"]}}}
        if not passed:
            result["reason"] = (f"LIT-1: p99 {m['p99']:.6f} (gate {g['p99']}), max {m['max']:.6f} (gate {g['max']}), "
                                f"kept fraction {m['kept_fraction']:.4f}" + (" (void)" if m["void"] else ""))
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"lit-pair: invalid run: {type(error).__name__}: {error}") from error


def lit_limit(context, name, spec, folder):
    """The light limit: eight lights with twelve in the scene (nearest eight kept) == the eight-light reference, bit for bit on
    the pane; the seven-light capture (one light fewer) must differ."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        images, problem = _load(ref, folder, name, ["lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"])
        if problem:
            return _finish(folder, problem)
        c12, c8, c7 = images["lit-limit-12"], images["lit-limit-8ref"], images["lit-limit-7ref"]
        if not (c12.shape == c8.shape == c7.shape):
            raise ValueError(f"lit-limit: the captures differ in size ({c12.shape}, {c8.shape}, {c7.shape})")
        height, width = c12.shape[:2]
        mask = compare.pane_mask(width, height)
        same = compare.exact(c12, c8, mask)
        other = compare.exact(c12, c7, mask)
        passed = same["differing"] == 0 and same["pixels"] > 0
        result = {"pass": bool(passed), "same": same, "other": other,
                  "controls": {"7ref": {"fails_gate": other["differing"] > 0, "differing": other["differing"]}}}
        if not passed:
            result["reason"] = f"lit-limit-12 differs from lit-limit-8ref on {same['differing']} of {same['pixels']} pane pixels"
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"lit-limit: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"lit-pair": lit_pair, "lit-limit": lit_limit}
