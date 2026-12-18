"""F16 ticket 15b (runner side, brief 15b1): the LIT-2 key `lit-shadow@csm` (the cascaded-shadow-map sun visibility on blended lit
fragments) and the captures it needs, over the three lit-shadow rigs of ticket 04's bench (`TransparencyValidation::litShadowScenarios()`,
the scenes of brief 15a1).

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  lit2-csm-pair  LIT-2 @csm: `lit-shadow-alpha1@csm` (blended, alpha 1, the CSM sun visibility on the transparent fragments) against
                 `lit-shadow-opaque@csm` (the reference, the opaque CSM sun visibility) on the visible pane minus its 1-pixel silhouette
                 band and the 2-pixel band around the analytic umbra, p99 / max of the relative luminance error against `gates.lit2`; the
                 control `visibility` is the capture `lit-shadow-alpha1@csm@visibility` (--debug-transparency-corrupt visibility) judged the
                 same way and must exceed the gate.
                 PRECONDITION (ticket round 4 m5; battery attempt 4 decision D11): the `shadow` linear signal of the opaque rig
                 (`lit-shadow-opaque-shadow@csm`, --capture-linear-signal shadow) is 1 on every channel of the unoccluded pane (lit2's
                 roi without the analytic umbra) exactly (PRECONDITION_GATE_FRACTION is 0: a reference deficit d can hide at most d of an equal
                 candidate error per pixel, and with the F16.46 receiver-plane tap none remains); otherwise the run is void (an invalid
                 run, verdict 3), never a gate fail.  The values below 1 and the largest deficit are published (attempt 4, before the fix:
                 16126 pixels at 1 - 2^-11, the largest float16 below 1, and one at 0.99658, the F15 CSM chain's acne and fast-maths
                 division; .scratch/f16/decisions/2026-12-02-delegated-owner-decisions.md D11, relaxed by e3eabef3, tightened again by
                 the F16.46 CSM fix).
                 DETERMINISM RECORD: the opaque capture of frame 126 must be identical to the one of frame 127 (the PCSS seed is the pixel
                 index, shaders/shadows.metal:536, so no temporal term is expected; --lighting-seed reaches no module these flags create);
                 a difference voids the run.
Module level is stdlib only (plan mode runs without numpy); numpy, tools/f16_reference.py and tools/f16_lit_compare.py are imported
inside the evaluator (an ImportError is a RuntimeError naming the command), and any other failure after the argument checks is an
invalid run (RuntimeError, verdict 3).  No number appears in KEYS.  `lit-shadow-half` is ticket 19's lit OVF-1 rig (19 adds its keys).
"""
import json
import pathlib
import re
import sys

# D11 (closure attempt 7, WP CSM): the precondition's tolerated deficit of the opaque shadow signal, as a fraction of the LIT-2 p99 gate.  The
# F16.46 receiver-plane tap and the shadow_filter clamp make a fully lit receiver read exactly 1.0 (device: below_one 0, max_deficit 0), so
# the tolerance is zero: any value below 1 on the unoccluded pane voids the run.
PRECONDITION_GATE_FRACTION = 0.0

UV_COMMAND = ("uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py "
              "--evaluate ...")

CSM_EXTRA = ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]

# f16-keys begin
KEYS = {
    "lit-shadow-opaque@csm": {"gate": None, "kind": "support", "owner": "15b", "threshold": None, "controls": [], "scene": "lit-shadow-opaque", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-shadow-opaque-f126@csm": {"gate": None, "kind": "support", "owner": "15b", "threshold": None, "controls": [], "scene": "lit-shadow-opaque", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "126", "--export-reference-frame", "126", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-shadow-opaque-shadow@csm": {"gate": None, "kind": "support", "owner": "15b", "threshold": None, "controls": [], "scene": "lit-shadow-opaque", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--capture-linear-signal", "shadow"]},
    "lit-shadow-alpha1@csm": {"gate": None, "kind": "support", "owner": "15b", "threshold": None, "controls": [], "scene": "lit-shadow-alpha1", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-shadow-alpha1@csm@visibility": {"gate": None, "kind": "support", "owner": "15b", "threshold": None, "controls": [], "scene": "lit-shadow-alpha1", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "visibility"]},
    "lit-shadow@csm": {"gate": "LIT-2", "kind": "lit2-csm-pair", "owner": "15b", "threshold": "lit2", "controls": ["visibility"], "scene": "lit-shadow-alpha1", "gated": True, "own_capture": False, "needs": ["lit-shadow-opaque@csm", "lit-shadow-opaque-f126@csm", "lit-shadow-opaque-shadow@csm", "lit-shadow-alpha1@csm", "lit-shadow-alpha1@csm@visibility"]},
    "lit-shadow-half@csm": {"gate": None, "kind": "support", "owner": "15b", "threshold": None, "controls": [], "scene": "lit-shadow-half", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
}
# f16-keys end

ACTIVATES = ["lit-shadow@csm", "pending:LIT-2:15b"]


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


def lit2_csm_pair(context, name, spec, folder):
    """LIT-2 @csm: the blended alpha-1 pane against the opaque pane (reference) under the cascaded shadow maps, on the visible pane minus
    the silhouette and umbra-boundary bands; the `visibility` control capture must exceed the gate.  Two preconditions void the run (an
    invalid run, not a gate fail): the opaque `shadow` signal must be 1 on the unoccluded pane within PRECONDITION_GATE_FRACTION of the
    p99 gate (ticket round 4 m5, decision D11), and the opaque
    captures of frames 126 and 127 must be identical (no temporal term)."""
    np, ref, compare = _tools()
    folder = pathlib.Path(folder)
    try:
        needs = spec["needs"]
        images, problem = _load(ref, folder, name, needs)
        if problem:
            return _finish(folder, problem)
        reference, f126, signal, candidate, control = (images[need] for need in needs)
        if not (reference.shape == f126.shape == signal.shape == candidate.shape == control.shape):
            raise ValueError(f"lit2-csm-pair: the captures differ in size ({reference.shape}, {f126.shape}, {signal.shape}, "
                             f"{candidate.shape}, {control.shape})")
        height, width = reference.shape[:2]
        visible, shadow = compare.shadow_rig(width, height)
        thresholds = ref.load_thresholds()
        g = thresholds["gates"][spec["threshold"]]

        band = compare.dilate(visible & shadow, 2) & compare.dilate(visible & ~shadow, 2)
        unoccluded = compare.erode(visible) & ~band & ~shadow
        n = int(np.count_nonzero(unoccluded))
        tolerance = float(g["p99"]) * PRECONDITION_GATE_FRACTION
        values = signal[unoccluded].astype(np.float64)
        deficit = np.float64(1.0) - values
        # closure a7 (WP CSM review): the signal must be 1 on BOTH sides (a value above 1 is as invalid as one below it), and the ROI must hold pixels
        # (an empty one proves nothing)
        precondition = {"unoccluded_pixels": n, "off": int(np.count_nonzero(np.abs(deficit) > tolerance)),
                        "below_one": int(np.count_nonzero(values < 1.0)), "above_one": int(np.count_nonzero(values > 1.0)),
                        "max_deficit": float(max(0.0, float(deficit.max()))) if deficit.size else 0.0,
                        "max_excess": float(max(0.0, float(-deficit.min()))) if deficit.size else 0.0, "tolerance": tolerance}
        if n == 0:
            reason = "precondition: the unoccluded pane of the shadow rig holds no pixel (the opaque shadow signal is not checked)"
            _finish(folder, {"pass": False, "void": True, "reason": reason, "controls": {}, "precondition": precondition})
            raise RuntimeError(reason)
        if precondition["off"] > 0 or not np.all(np.isfinite(values)):
            reason = (f"precondition: the opaque shadow signal differs from 1 by more than {tolerance:g} on {precondition['off']} channel "
                      f"values of the unoccluded pane ({n} pixels; {precondition['below_one']} below 1, {precondition['above_one']} above 1; "
                      f"largest deficit {precondition['max_deficit']:.6f}, largest excess {precondition['max_excess']:.6f})")
            _finish(folder, {"pass": False, "void": True, "reason": reason, "controls": {}, "precondition": precondition})
            raise RuntimeError(reason)

        deterministic = bool(np.array_equal(f126, reference))
        if not deterministic:
            k = int(np.count_nonzero(f126 != reference))
            reason = f"the opaque CSM reference differs between frames 126 / 127 on {k} values (no temporal term is expected)"
            _finish(folder, {"pass": False, "void": True, "reason": reason, "controls": {}, "deterministic": False})
            raise RuntimeError(reason)

        m = compare.lit2(candidate, reference, visible, shadow, thresholds)
        passed = (not m["void"]) and m["p99"] <= g["p99"] and m["max"] <= g["max"]
        c = compare.lit2(control, reference, visible, shadow, thresholds)
        result = {"pass": bool(passed), **m, "precondition": precondition, "deterministic": True,
                  "controls": {"visibility": {"fails_gate": bool(c["max"] > g["max"]), "max": c["max"]}}}
        if not passed:
            result["reason"] = (f"LIT-2: p99 {m['p99']:.6f} (gate {g['p99']}), max {m['max']:.6f} (gate {g['max']}), "
                                f"kept fraction {m['kept_fraction']:.4f}" + (" (void)" if m["void"] else ""))
        return _finish(folder, result)
    except Exception as error:  # noqa: BLE001 - any failure after the argument checks is an invalid run
        raise RuntimeError(f"lit2-csm-pair: invalid run: {type(error).__name__}: {error}") from error


KINDS = {"lit2-csm-pair": lit2_csm_pair}
