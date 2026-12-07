#!/usr/bin/env python3
"""F16.46 (closure attempt 7, WP CSM, decision D11): the judge of the CSM receiver-plane tap and of the solar spatial filter.

  python3 -I tools/f16_csm_check.py run      --binary BIN --out DIR [--control plane-ignored]   (captures; run it under tools/gpu_lock.py)
  python3 -I tools/f16_csm_check.py capture  --binary BIN --out DIR                            (the seven captures only, no judgement: the build of an
                                                                                                 older marker has no fix to judge, its pfm are compared)
  python3 -I tools/f16_csm_check.py evaluate --out DIR [--control plane-ignored]               (judges existing captures, no GPU process)

Needs numpy (`uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_csm_check.py ...`).

Defects judged (docs/F16_HANDOFF.md D11, both measured on the F15 CSM path before the fix):
  (a) acne bands: the ghost room (`--material-scenario blend-ghost-none`, F14 off, 1280x720, frame 63) under the CSM sun against the same room
      under the ray-traced sun (`--rt on --shadows rt`, the reference: its floor is lit everywhere).  Two floor patches: the row means of the
      HDR luminance, detrended by a cubic (the perspective gradient), have an RMS relative to the patch mean (`row_rms`); the CSM/RT luminance
      ratio per pixel must not fall below `RATIO_MIN` anywhere.  Before the fix: row_rms 0.156 / 0.161 (RT 0.00002 / 0.00001), ratio 0.52..1.0.
  (b) exactness of a lit receiver: `lit-shadow-opaque`, the shadow linear signal (`--capture-linear-signal shadow`, 8192 maps, frame 127) under
      CSM and under RT.  A pixel is FULLY LIT when its RT signal is 1.0 (or 1 - 2^-11, the RT chain's fast-maths ulp: the clamp is CSM only) on all
      channels in the whole (2 GUARD + 1)^2 window around it (no penumbra or umbra within GUARD pixels, and no sampling noise).  Every such pixel must
      read exactly 1.0 on every channel in the CSM signal.  Before the fix: 88121 of 890883 pixels in (0.98, 1] below 1; 2^-11 is the fast-maths
      ulp of the solar filter's division (clamped to the neighbours' range by shadow_filter), every larger step was acne.
  (c) no new peter-panning, measured against the RT signal: (1) per image row the longest run of LEAK pixels (RT shadow < 0.5, CSM lit >= 0.5)
      and of OVER-DARK pixels (the opposite) is an edge displacement in pixels, on the floor of the ghost room (the shadow-normal capture selects
      the floor, normal y >= 0.99: the side walls face away from the sun and their sun signal is not a shadow edge) and on the whole lit-shadow
      scene (the bar and the plate stand on the floor: contact casters; the pane and the sphere cast onto it); the runs of the fix must not
      exceed those of the control (`--debug-csm-plane off` = the F15 rule, same tool) by more than `EDGE_MARGIN_PX` nor `EDGE_MAX_PX`;
      (2) the contact case: the ghost sphere stands on the floor, and in the floor window around its RT shadow (the RT shadow's bounding box
      plus 20 px) the CSM shadow mass sum(1 - signal) over the RT shadow mass must stay in [`CONTACT_MASS_MIN`, `CONTACT_MASS_MAX`] (a shadow
      that detaches from its contact shrinks, one that fattens or bands grows).  Before the fix the ratio is 8.2 (acne), after 1.11.
Scope: the three scenes have no transmissive or feature caster, i.e. no F15.1 receiver-plane filter bias (SHADOW_FLAG_TRANSMITTANCE_MAP /
SHADOW_FLAG_RECEIVER_PLANE_BIAS clear): that is where the receiver-plane carry acts; a scene with that bias keeps the F15 tap and its bias (the corpus
models all have it: tools/f16_corpus.py pins their CSM captures to the F15 ones).
Every run is made under API + shader validation (MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1, `--no-pipeline-archive --pipeline-sync`).

`--control plane-ignored` repeats the captures with `--debug-csm-plane off` (the F15 tap rule: the receiver's depth at its own uv against the
sampler's nearest texel and a quarter-texel slope bias) into `<out>/control-plane-ignored` and requires gates (a) and (b) to FAIL there: the
negative control that proves the gates can fail.

Output lines (the battery's expect_regex): `GATE <name> PASS|FAIL <numbers>`, `CONTROL <name> FAILS|PASSES <numbers>`, `VERDICT PASS|FAIL`.
Exit: 0 all gates met (and, with --control, every control failed its gate); 1 a gate failed or a control passed; 2 usage; 6 a capture failed.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]

# --- thresholds (decided from the measurements of .scratch/f16/closure-a7/reports/CSM.md; a value changes only with that evidence) -------
PATCHES = {"left-floor": (520, 700, 400, 540), "centre-floor": (560, 700, 560, 720)}  # rows R0..R1, columns C0..C1 of the 1280 x 720 ghost room
BAND_RMS_MAX = 1e-4        # row_rms of the CSM floor patches, relative to the patch mean (RT 2e-6 / 7e-7, the fix equal to RT, before the fix 0.156 / 0.161)
RATIO_MIN = 0.999          # the smallest CSM / RT luminance ratio on the floor patches (the fix 1.0 exactly, before the fix 0.447)
GUARD = 6                  # pixels around a fully lit pixel that must be lit in the RT signal too
RT_LIT_TOLERANCE = 2.0 ** -11  # the RT chain keeps its fast-maths solar filter (the clamp is CSM only, the corpus identity gates are byte exact): its lit
                           # pixels read 1 or 1 - 2^-11, so the RT reference counts as lit within one float16 step below 1
EDGE_MARGIN_PX = 1         # a run (leak or over-dark) of the fix may exceed the F15 rule's by this many pixels at most
EDGE_MAX_PX = 7            # the longest leak or over-dark run per row (the F15 rule measured 7 on the ghost floor, the fix 6)
CONTACT_MASS_MIN = 0.9     # CSM shadow mass / RT shadow mass in the contact window: a shrinking shadow is peter-panning
CONTACT_MASS_MAX = 1.25    # and a fattening / banded one is acne (the fix 1.11, the F15 rule 8.2)
CONTACT_MARGIN_PX = 20     # the window around the RT shadow's bounding box on the floor

GHOST = ["--scene", "procedural", "--bench", "2", "--material-scenario", "blend-ghost-none", "--render-path", "visibility", "--geometry-path", "mesh",
         "--resolution", "1280x720", "--frames", "64", "--warmup", "0", "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync",
         "--no-gpu-timing", "--pipeline-sync", "--no-pipeline-archive", "--offscreen", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
         "--ao", "off", "--lighting-denoise", "off", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--capture-linear-frame", "63"]
LIT = ["--scene", "procedural", "--bench", "2", "--material-scenario", "lit-shadow-opaque", "--render-path", "visibility", "--geometry-path", "mesh",
       "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
       "--resolution", "1280x720", "--frames", "128", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
       "--pipeline-sync", "--no-pipeline-archive", "--transparency", "on", "--shadow-map-size", "8192", "--lighting-seed", "1", "--specular-ms", "on",
       "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--capture-linear-frame", "127"]
SUN = {"csm": ["--rt", "off", "--shadows", "csm"], "rt": ["--rt", "on", "--shadows", "rt"]}
# name -> (command prefix, sun mode, signal)
CAPTURES = {
    "ghost-csm-hdr": (GHOST, "csm", "hdr"), "ghost-rt-hdr": (GHOST, "rt", "hdr"),
    "ghost-csm-shadow": (GHOST, "csm", "shadow"), "ghost-rt-shadow": (GHOST, "rt", "shadow"), "ghost-csm-normal": (GHOST, "csm", "shadow-normal"),
    "lit-csm-shadow": (LIT, "csm", "shadow"), "lit-rt-shadow": (LIT, "rt", "shadow"),
}
CONTROL_NAME = "plane-ignored"


def capture_command(binary, name, out, control=False):
    prefix, sun, signal = CAPTURES[name]
    command = [str(binary)] + prefix + SUN[sun] + ["--capture-linear", str(pathlib.Path(out) / f"{name}.pfm"), "--capture-linear-signal", signal]
    if control and sun == "csm":
        command += ["--debug-csm-plane", "off"]
    return command


def run_captures(binary, out, control=False):
    """Every capture through tools/run_checked.py (raw status, signal, EXIT marker, log under <out>/<name>/) under API + shader validation, then
    tools/f16_collect.py --only metal on each record: a validation message of the Metal debug layers fails the run."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MTL_DEBUG_LAYER="1", MTL_DEBUG_LAYER_WARNING_MODE="nslog", MTL_SHADER_VALIDATION="1", MTL_SHADER_VALIDATION_REPORT_TO_STDERR="1")
    names = [n for n in CAPTURES if not control or CAPTURES[n][1] == "csm"]
    failed = 0
    for name in names:
        command = capture_command(binary, name, out, control)
        record = out / f"record-{name}"
        (out / f"{name}.cmd").write_text(" ".join(command) + "\n")
        done = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "run_checked.py"), "--record", str(record), "--timeout", "600", "--"] + command,
                              env=env, cwd=REPO, capture_output=True, text=True)
        collected = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "f16_collect.py"), str(record), "--only", "metal"], cwd=REPO,
                                   capture_output=True, text=True)
        clean = collected.returncode == 0 and "collected: nothing" in collected.stdout
        ok = done.returncode == 0 and clean and (out / f"{name}.pfm").is_file()
        failed += 0 if ok else 1
        print(f"CAPTURE {name} {'ok' if ok else 'FAILED'} exit {done.returncode}; {(done.stdout.strip().splitlines() or [''])[-1]}; {collected.stdout.strip()}")
    print(f"{'PASS' if not failed else 'FAIL'}: {len(names)} runs, {failed} failed")
    return 6 if failed else 0


# --- the judges (numpy) ---------------------------------------------------------------------------------------------------------------
def luminance(image):
    return 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]


def detrended_rms(values):
    import numpy as np
    x = np.linspace(-1.0, 1.0, len(values))
    fit = np.polyval(np.polyfit(x, values, 3), x)
    return float(np.sqrt(np.mean((values - fit) ** 2)))


def band_stats(csm_lum, rt_lum, patch):
    """Row-mean RMS of the CSM patch after a cubic detrend (relative to its mean), the same for RT, the smallest CSM / RT ratio and the share of
    pixels below 0.9 of the RT luminance."""
    import numpy as np
    r0, r1, c0, c1 = patch
    a = csm_lum[r0:r1, c0:c1].astype(np.float64)
    b = rt_lum[r0:r1, c0:c1].astype(np.float64)
    ratio = a / np.maximum(b, 1e-12)
    return {"csm_row_rms": detrended_rms(a.mean(axis=1)) / float(a.mean()), "rt_row_rms": detrended_rms(b.mean(axis=1)) / float(b.mean()),
            "ratio_min": float(ratio.min()), "below_0.9": float((ratio < 0.9).mean())}


def fully_lit_mask(rt_signal, guard=GUARD, rt_tolerance=0.0):
    """Pixels whose RT signal is 1.0 (within rt_tolerance, 0 for the judge) on every channel over the whole (2 guard + 1)^2 window (a sliding
    minimum along both axes)."""
    import numpy as np
    one = np.all(rt_signal >= np.float32(1.0 - rt_tolerance), axis=2)
    padded = np.pad(one, guard, constant_values=False)
    h, w = one.shape
    rows = np.ones_like(one)
    for dy in range(2 * guard + 1):
        rows &= padded[dy:dy + h, guard:guard + w]
    padded = np.pad(rows, ((0, 0), (guard, guard)), constant_values=False)
    out = np.ones_like(one)
    for dx in range(2 * guard + 1):
        out &= padded[:, dx:dx + w]
    return out


def lit_exactness(csm_signal, rt_signal, guard=GUARD, rt_tolerance=0.0):
    """(fully lit pixels, channel values != 1.0 on them, the pixels with a value != 1.0, the largest deficit, the number of values 1 - 2^-11).
    rt_tolerance = RT_LIT_TOLERANCE in the judge: the RT chain's solar filter is not clamped (its lit pixels read 1 - 2^-11 too)."""
    import numpy as np
    mask = fully_lit_mask(rt_signal, guard, rt_tolerance)
    values = csm_signal[mask]
    off = values != 1.0
    low = np.float32(1.0 - 2.0 ** -11)
    return {"fully_lit_pixels": int(mask.sum()), "off_values": int(off.sum()), "off_pixels": int(np.any(off, axis=1).sum()) if values.size else 0,
            "max_deficit": float(1.0 - values.min()) if values.size else 0.0, "ulp_values": int((values == low).sum())}


def longest_runs(flags):
    """The longest run of True per row, as an array of ints."""
    import numpy as np
    h, w = flags.shape
    best = np.zeros(h, dtype=np.int64)
    run = np.zeros(h, dtype=np.int64)
    for x in range(w):
        run = np.where(flags[:, x], run + 1, 0)
        best = np.maximum(best, run)
    return best


def edge_stats(csm_signal, rt_signal, roi=None):
    """Leak (RT shadow, CSM lit) and over-dark (CSM shadow, RT lit) pixels and the longest run of each per image row, in pixels (inside `roi`)."""
    import numpy as np
    csm = csm_signal.min(axis=2) >= 0.5
    rt = rt_signal.min(axis=2) >= 0.5
    inside = np.ones_like(csm) if roi is None else roi
    leak, dark = (~rt) & csm & inside, rt & (~csm) & inside
    return {"rt_shadow_pixels": int(((~rt) & inside).sum()), "leak_pixels": int(leak.sum()), "dark_pixels": int(dark.sum()),
            "leak_run_max": int(longest_runs(leak).max()), "dark_run_max": int(longest_runs(dark).max())}


def floor_mask(normal_signal):
    return normal_signal[..., 1] >= 0.99


def contact_stats(csm_signal, rt_signal, floor, margin=CONTACT_MARGIN_PX):
    """CSM shadow mass over RT shadow mass on the floor window around the RT shadow (the ghost sphere's contact shadow)."""
    import numpy as np
    dark = (rt_signal.min(axis=2) < 0.5) & floor
    ys, xs = np.nonzero(dark)
    if len(ys) == 0:
        return {"window_pixels": 0, "rt_mass": 0.0, "csm_mass": 0.0, "mass_ratio": 0.0}
    window = np.zeros(floor.shape, dtype=bool)
    window[max(ys.min() - margin, 0):ys.max() + margin, max(xs.min() - margin, 0):xs.max() + margin] = True
    window &= floor
    rt_mass = float((1.0 - rt_signal[..., 0])[window].sum())
    csm_mass = float((1.0 - csm_signal[..., 0])[window].sum())
    return {"window_pixels": int(window.sum()), "rt_mass": rt_mass, "csm_mass": csm_mass, "mass_ratio": csm_mass / rt_mass if rt_mass > 0 else 0.0}


def read(out, name):
    sys.path.insert(0, str(REPO / "tools"))
    import f16_reference as ref
    return ref.read_pfm(pathlib.Path(out) / f"{name}.pfm")


def measure_one(csm_folder, rt_folder):
    """Every number of one capture folder against the RT captures of `rt_folder`: the band stats per patch, the lit exactness, the edge stats."""
    ghost_csm, ghost_rt = read(csm_folder, "ghost-csm-hdr"), read(rt_folder, "ghost-rt-hdr")
    result = {"bands": {n: band_stats(luminance(ghost_csm), luminance(ghost_rt), p) for n, p in PATCHES.items()}}
    result["lit"] = lit_exactness(read(csm_folder, "lit-csm-shadow"), read(rt_folder, "lit-rt-shadow"), rt_tolerance=RT_LIT_TOLERANCE)
    floor = floor_mask(read(csm_folder, "ghost-csm-normal"))
    ghost_s_csm, ghost_s_rt = read(csm_folder, "ghost-csm-shadow"), read(rt_folder, "ghost-rt-shadow")
    result["edges"] = {"ghost-floor": edge_stats(ghost_s_csm, ghost_s_rt, floor),
                       "lit": edge_stats(read(csm_folder, "lit-csm-shadow"), read(rt_folder, "lit-rt-shadow"))}
    result["contact"] = contact_stats(ghost_s_csm, ghost_s_rt, floor)
    return result


def measure(out):
    return measure_one(out, out)


def gate_bands(m):
    ok = all(b["csm_row_rms"] <= BAND_RMS_MAX and b["ratio_min"] >= RATIO_MIN for b in m["bands"].values())
    numbers = " ".join(f"{n}: row_rms {b['csm_row_rms']:.2e} (rt {b['rt_row_rms']:.2e}) ratio_min {b['ratio_min']:.4f} below0.9 {b['below_0.9']:.4f};" for n, b in m["bands"].items())
    return ok, f"{numbers} limits row_rms <= {BAND_RMS_MAX}, ratio_min >= {RATIO_MIN}"


def gate_lit(m):
    lit = m["lit"]
    ok = lit["fully_lit_pixels"] > 0 and lit["off_values"] == 0
    return ok, (f"fully_lit_pixels {lit['fully_lit_pixels']} off_values {lit['off_values']} off_pixels {lit['off_pixels']} "
                f"max_deficit {lit['max_deficit']:.6f} ulp_values {lit['ulp_values']} limit off_values == 0")


def gate_edges(m, control=None):
    worst = max(max(e["leak_run_max"], e["dark_run_max"]) for e in m["edges"].values())
    ok = worst <= EDGE_MAX_PX
    numbers = " ".join(f"{n}: rt_shadow {e['rt_shadow_pixels']} leak {e['leak_pixels']} (run {e['leak_run_max']}) dark {e['dark_pixels']} (run {e['dark_run_max']});"
                       for n, e in m["edges"].items())
    contact = m["contact"]
    ok = ok and CONTACT_MASS_MIN <= contact["mass_ratio"] <= CONTACT_MASS_MAX
    numbers += f" contact: window {contact['window_pixels']} px, shadow mass csm {contact['csm_mass']:.1f} / rt {contact['rt_mass']:.1f} = {contact['mass_ratio']:.4f};"
    if control is not None:
        for n, e in m["edges"].items():
            for kind in ("leak_run_max", "dark_run_max"):
                if e[kind] > control["edges"][n][kind] + EDGE_MARGIN_PX:
                    ok = False
    return ok, (f"{numbers} limits run <= {EDGE_MAX_PX} and <= the F15 rule's + {EDGE_MARGIN_PX}, contact mass ratio in "
                f"[{CONTACT_MASS_MIN}, {CONTACT_MASS_MAX}]")


def evaluate(out, with_control=False):
    out = pathlib.Path(out)
    m = measure(out)
    control = measure_one(out / f"control-{CONTROL_NAME}", out) if with_control else None
    failed = False
    for name, gate in (("BANDS", gate_bands), ("LIT-EXACT", gate_lit), ("EDGES", None)):
        ok, text = gate(m) if gate else gate_edges(m, control)
        failed |= not ok
        print(f"GATE {name} {'PASS' if ok else 'FAIL'} {text}")
    if control is not None:
        for name, gate in (("bands", gate_bands), ("lit-exact", gate_lit), ("contact", gate_edges)):
            ok, text = gate(control)
            failed |= ok
            print(f"CONTROL {CONTROL_NAME}-{name} {'PASSES' if ok else 'FAILS'} {text}")
    (out / "summary.json").write_text(json.dumps({"measured": m, "control": control}, indent=1, sort_keys=True))
    print(f"VERDICT {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "capture", "evaluate"))
    parser.add_argument("--binary")
    parser.add_argument("--out", required=True)
    parser.add_argument("--control", choices=(CONTROL_NAME,))
    args = parser.parse_args(argv)
    if args.mode in ("run", "capture"):
        if not args.binary:
            parser.error(f"{args.mode} needs --binary")
        code = run_captures(args.binary, args.out)
        if args.mode == "capture":
            return code
        if code == 0 and args.control:
            code = run_captures(args.binary, pathlib.Path(args.out) / f"control-{CONTROL_NAME}", control=True)
        if code != 0:
            return code
    return evaluate(args.out, with_control=bool(args.control))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
