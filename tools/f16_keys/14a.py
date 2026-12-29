"""F16 ticket 14a (runner side, brief 14a1): the LIT-1 key and the light-limit key of the lit blended surfaces, with the seven
lit rigs of ticket 04's bench (`TransparencyValidation::litScenarios()`).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  lit-pair   LIT-1: `lit-grid-alpha1` (blended, alpha 1) against `lit-grid-opaque` (the reference) on the 1-pixel eroded sphere
             mask, p99 / max of the relative luminance error against `gates.lit1`; the control `sun` is the capture
             `lit-grid-alpha1@sun` (--debug-transparency-corrupt sun) judged the same way and must exceed the gate.
  lit-limit  twelve lights in the scene == the eight-light reference, bit for bit on the pane (the engine keeps the eight nearest);
             the control `7ref` (seven lights) must differ.
Module level is stdlib only: a plan runs without numpy.  No number appears in KEYS.  `lit-grid-half` is ticket 19's lit OVF-1 rig (19 adds
its key).
"""
import pathlib

from f16_evaluation import finish, import_tools, load_images

LIT_EXTRA = ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]

# f16-keys begin
KEYS = {
    "lit-grid-opaque": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-grid-opaque", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-grid-alpha1": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-grid-alpha1", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-grid-alpha1@sun": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-grid-alpha1", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "sun"]},
    "lit-grid": {"gate": "LIT-1", "kind": "lit-pair", "threshold": "lit1", "controls": ["sun"], "scene": "lit-grid-alpha1", "gated": True, "own_capture": False, "needs": ["lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun"]},
    "lit-limit-12": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-limit-12", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit-8ref": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-limit-8ref", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit-7ref": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-limit-7ref", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit": {"gate": None, "kind": "lit-limit", "threshold": None, "controls": ["7ref"], "scene": "lit-limit-12", "gated": True, "own_capture": False, "needs": ["lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"]},
    "lit-grid-half": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-grid-half", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
}
# f16-keys end


def lit_pair(context, name, spec, folder):
    """LIT-1: the blended alpha-1 grid against the opaque grid (reference) on the eroded sphere mask; the `sun` control capture
    (the sun left out of the transparent light list) must exceed the gate."""
    ref, compare = import_tools("f16_reference", "f16_lit_compare")
    folder = pathlib.Path(folder)
    images, problem = load_images(ref, folder, name, ["lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun"])
    if problem:
        return finish(folder, problem)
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
    return finish(folder, result)


def lit_limit(context, name, spec, folder):
    """The light limit: eight lights with twelve in the scene (nearest eight kept) == the eight-light reference, bit for bit on
    the pane; the seven-light capture (one light fewer) must differ."""
    ref, compare = import_tools("f16_reference", "f16_lit_compare")
    folder = pathlib.Path(folder)
    images, problem = load_images(ref, folder, name, ["lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"])
    if problem:
        return finish(folder, problem)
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
    return finish(folder, result)


KINDS = {"lit-pair": lit_pair, "lit-limit": lit_limit}
