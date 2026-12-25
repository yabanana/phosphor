"""F16 ticket 15a (runner side, brief 15a1): the LIT-2 key `lit-shadow@rt` (the sun visibility ray on blended lit fragments) and the
captures it needs, with the three lit-shadow rigs of ticket 04's bench (`TransparencyValidation::litShadowScenarios()`).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  lit2-pair  LIT-2: `lit-shadow-alpha1` (blended, alpha 1, the RT sun ray on the transparent fragments) against `lit-shadow-opaque`
             (the reference, the opaque RT sun ray) on the visible pane minus its 1-pixel silhouette band and the 2-pixel band around the
             analytic umbra, p99 / max of the relative luminance error against `gates.lit2`; the control `visibility` is the capture
             `lit-shadow-alpha1@rt@visibility` (--debug-transparency-corrupt visibility) judged the same way and must exceed the gate.
             The temporal-noise rule (review F4): the opaque capture of frame 126 (`lit-shadow-opaque-f126@rt`) against the one of frame
             127 over the same roi must be below a third of the gate, else the key fails and names "raise --frames".
Module level is stdlib only: a plan runs without numpy.  No number appears in KEYS.  `lit-shadow-half` is ticket 19's lit OVF-1 rig (19
adds its keys).
"""
import pathlib

from f16_evaluation import finish, import_tools, load_images


LIT2_EXTRA = ["--rt", "on", "--shadows", "rt", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]

# f16-keys begin
KEYS = {
    "lit-shadow-opaque@rt": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-shadow-opaque", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-shadow-opaque-f126@rt": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-shadow-opaque", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--frames", "128", "--capture-linear-frame", "126", "--export-reference-frame", "126", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-shadow-alpha1@rt": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-shadow-alpha1", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-shadow-alpha1@rt@visibility": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-shadow-alpha1", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "visibility"]},
    "lit-shadow@rt": {"gate": "LIT-2", "kind": "lit2-pair", "threshold": "lit2", "controls": ["visibility"], "scene": "lit-shadow-alpha1", "gated": True, "own_capture": False, "needs": ["lit-shadow-opaque@rt", "lit-shadow-opaque-f126@rt", "lit-shadow-alpha1@rt", "lit-shadow-alpha1@rt@visibility"]},
    "lit-shadow-half@rt": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "lit-shadow-half", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
}
# f16-keys end


def lit2_pair(context, name, spec, folder):
    """LIT-2: the blended alpha-1 pane against the opaque pane (reference) on the visible pane minus the silhouette and umbra-boundary bands;
    the `visibility` control capture (the visibility ray left out of the transparent lit fragment) must exceed the gate; the opaque
    capture of frame 126 against the reference (frame 127) must be below a third of the gate (temporal noise of the opaque sun ray, which
    is seeded per frame: shaders/shadows.metal:564)."""
    ref, compare = import_tools("f16_reference", "f16_lit_compare")
    folder = pathlib.Path(folder)
    needs = ["lit-shadow-opaque@rt", "lit-shadow-opaque-f126@rt", "lit-shadow-alpha1@rt", "lit-shadow-alpha1@rt@visibility"]
    images, problem = load_images(ref, folder, name, needs)
    if problem:
        return finish(folder, problem)
    reference, f126, candidate, control = (images[need] for need in needs)
    if not (reference.shape == f126.shape == candidate.shape == control.shape):
        raise ValueError(f"lit2-pair: the captures differ in size ({reference.shape}, {f126.shape}, {candidate.shape}, {control.shape})")
    height, width = reference.shape[:2]
    thresholds = ref.load_thresholds()
    visible, shadow = compare.shadow_rig(width, height)
    g = thresholds["gates"][spec["threshold"]]
    n = compare.lit2(f126, reference, visible, shadow, thresholds)
    noisy = bool(n["p99"] > g["p99"] / 3 or n["max"] > g["max"] / 3)
    m = compare.lit2(candidate, reference, visible, shadow, thresholds)
    passed = (not m["void"]) and (not noisy) and m["p99"] <= g["p99"] and m["max"] <= g["max"]
    c = compare.lit2(control, reference, visible, shadow, thresholds)
    result = {"pass": bool(passed), **m, "noise": {"p99": n["p99"], "max": n["max"], "noisy": noisy},
              "controls": {"visibility": {"fails_gate": bool(c["max"] > g["max"]), "max": c["max"]}}}
    if not passed:
        reason = (f"LIT-2: p99 {m['p99']:.6f} (gate {g['p99']}), max {m['max']:.6f} (gate {g['max']}), "
                  f"kept fraction {m['kept_fraction']:.4f}" + (" (void)" if m["void"] else ""))
        if noisy:
            reason += (f"; the opaque reference is noisy (frames 126 / 127: p99 {n['p99']:.6f}, max {n['max']:.6f}, limit a third of the "
                       f"gate): raise --frames")
        result["reason"] = reason
    return finish(folder, result)


KINDS = {"lit2-pair": lit2_pair}
