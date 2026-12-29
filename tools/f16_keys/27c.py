"""F16 closure round (attempt 7), ticket 27c case (iv): a routed volume beside a SOFT emitter in one frame.

Brief 27c's final-battery row (4): "35b's `particles-soft` (case (ii)) and, if 27b1 provides one, a routed-volume rig with a SOFT emitter (case
(iv)): 0 ULP against `pre-27c`".  27b1 provided none (its one emitter rig, `ras-foreground/emitter=1`, is a hard 33a emitter), so case (iv) was
uncovered.  The bench now has `ras-foreground/emitter=soft` (src/testbench/transparency_validation.{h,cpp}: the same emitter with a soft-fade
distance of 6 m, 3 m in front of the checker), which draws, in one frame, the routed slab (its fragments read the full-size opaque depth copy) and
a particle draw that fades against that same copy.

A 0 ULP identity against `pre-27c` cannot be formed for this rig: the scenario does not exist in that build, nor in `at-27b1`.  The key judges
the same frame on the final binary by what the case protects:

  ras-foreground@emitter-soft   kind `ras1-exit-soft`: RAS-1 on the slab mask against the reference fed with the rig's own opaque capture
                                (tools/f16_keys/27b.py `ras1_exit`, with its control `no-foreground-test` and the `particles.drawn_last >= 1`
                                evidence: a shared copy broken by the soft particle draw would move the slab), plus the soft fade itself: over
                                the emitter's footprint (the pixels where the hard emitter's capture `ras-foreground@emitter` differs from the
                                plain rig's `ras-foreground@model` by more than EMITTER_DELTA), the summed |soft - plain| over the summed
                                |hard - plain| lies strictly between SOFT_RATIO_MIN and SOFT_RATIO_MAX (the fade acts: a ratio of 1 is a hard
                                particle, 0 an absent one).  Control `no-fade` replaces the soft capture by the hard one: the ratio is 1 and
                                the evidence must fail.

Run `--only ras-foreground/emitter=soft@opaque --only ras-foreground@emitter-soft --only ras-foreground@emitter
--only ras-foreground/emitter=1@opaque --only ras-foreground@model --only ras-foreground@opaque` (the needs are captures of their own keys).
Module level is stdlib only: a plan runs without numpy.
"""
import pathlib

from f16_evaluation import finish, import_tools, key_module, load_images

# The soft-fade evidence (this closure round's own bounds, not decision-12 thresholds): the emitter plane is 3 m in front of the checker and
# the soft distance 6 m, so the fade is about one half; the bounds only separate "the fade acts" from "hard" (ratio 1) and "absent" (ratio 0).
SOFT_RATIO_MIN = 0.2
SOFT_RATIO_MAX = 0.8
EMITTER_DELTA = 0.02       # summed |difference| over the three channels that marks a pixel of the hard emitter's footprint
EMITTER_MIN_PIXELS = 500   # the footprint of the hard emitter spans thousands of pixels; fewer means the rig did not draw it

# f16-keys begin
KEYS = {
    "ras-foreground/emitter=soft@opaque": {"gate": None, "kind": "support", "threshold": None, "controls": [], "scene": "ras-foreground/emitter=soft", "gated": False, "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--capture-linear-signal", "opaque"]},
    "ras-foreground@emitter-soft": {"gate": "RAS-1", "kind": "ras1-exit-soft", "threshold": "ras1", "controls": ["no-foreground-test", "no-fade"], "scene": "ras-foreground/emitter=soft", "gated": True, "needs": ["ras-foreground/emitter=soft@opaque", "ras-foreground@emitter", "ras-foreground@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]},
}
# f16-keys end


def soft_fade(np, own, hard, base):
    """{"emitter_pixels", "soft_ratio", "ok"}: the fade of `own` (the soft capture) over the footprint of `hard` against `base`."""
    delta = np.abs(hard - base).sum(axis=-1)
    footprint = delta > EMITTER_DELTA
    count = int(footprint.sum())
    if count < EMITTER_MIN_PIXELS:
        return {"emitter_pixels": count, "soft_ratio": None, "ok": False}
    hard_sum = float(delta[footprint].sum())
    soft_sum = float(np.abs(own - base).sum(axis=-1)[footprint].sum())
    ratio = soft_sum / hard_sum
    return {"emitter_pixels": count, "soft_ratio": ratio, "ok": bool(SOFT_RATIO_MIN < ratio < SOFT_RATIO_MAX)}


def ras1_exit_soft(context, name, spec, folder):
    """RAS-1 of the slab beside the soft emitter (27b's `ras1_exit`, drawn evidence included) and the soft fade over the emitter's footprint."""
    base_module = key_module(__file__, "27b")
    folder = pathlib.Path(folder)
    plain = dict(spec, controls=[control for control in spec["controls"] if control != "no-fade"])
    result = base_module.ras1_exit(context, name, plain, folder)
    if "mean" not in result:  # a missing capture, or a column that does not apply: nothing more to judge
        return result
    np, ref = import_tools("numpy", "f16_reference")
    needs = spec["needs"]
    images, problem = load_images(ref, folder, name, needs[1:])
    if problem:
        return finish(folder, dict(problem, controls=result.get("controls", {})))
    own = ref.read_pfm(folder / "engine.pfm")
    hard, base = images[needs[1]], images[needs[2]]
    if not (own.shape == hard.shape == base.shape):
        raise ValueError("the captures differ in size")
    evidence = soft_fade(np, own, hard, base)
    control = soft_fade(np, hard, hard, base)  # no-fade: the soft capture replaced by the hard one
    result["soft_fade"] = evidence
    result["controls"]["no-fade"] = {"fails_gate": bool(not control["ok"]), "soft_ratio": control["soft_ratio"]}
    if not evidence["ok"]:
        result["pass"] = False
        ratio = evidence["soft_ratio"]
        reason = (f"soft fade: emitter footprint {evidence['emitter_pixels']} pixels (needs {EMITTER_MIN_PIXELS})" if ratio is None else
                  f"soft fade: |soft - plain| / |hard - plain| = {ratio:.4f} outside ({SOFT_RATIO_MIN}, {SOFT_RATIO_MAX})")
        result["reason"] = (result["reason"] + "; " if result.get("reason") else "") + reason
    print(f"{name}: soft ratio {evidence['soft_ratio']} over {evidence['emitter_pixels']} emitter pixels")
    return finish(folder, result)


KINDS = {"ras1-exit-soft": ras1_exit_soft}
