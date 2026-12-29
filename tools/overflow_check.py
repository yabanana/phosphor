#!/usr/bin/env python3
"""Forced-overflow checks (macOS, GPU): a frame drawn through the indexed overflow fallback must match the frame that the
meshlet/visibility path draws.

  overflow_check.py CASE BINARY OUTDIR [SCENARIO]
  exit 0 PASS, 1 FAIL, 2 usage, 3 GPU busy, 4 a run gave nothing to compare

Each case runs its fixture as it is and once more with --debug-meshlets 1 --debug-meshlets-corrupt count, which draws every frame
through the fallback; the meshlet self-check then fails by design (exit 1).  An image passes when every mean difference is at most
LIMIT.  The words of EXTRA_ARGS end the command of both runs, so they win over the options of the case.  A case has the name of the
script that the recorded F16 battery steps start; those steps also read the printed lines."""
import argparse
import math
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gpu_lock  # noqa: E402
import pfm  # noqa: E402

LIMIT = 2e-3      # indexed and visibility shading differ only in derivatives (measured mean differences <= 4e-5)
MAX_ANGLE = 1.0   # degrees between two encoded directions
FORCED = "--debug-meshlets 1 --debug-meshlets-corrupt count".split()
FRAME = ("--scene procedural --render-path visibility --geometry-path mesh --ao off --lighting-denoise custom --post --upscaler native "
         "--resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync ")
MATERIAL = FRAME + "--bench 2 --rt off --shadows off --lighting legacy --gi off --lighting-seed 1 --material-scenario "
HDR = " --capture-linear-signal hdr --capture-linear-frame 63 --capture-linear"
MATERIAL_HDR = " --reflection-samples 8 --debug-lighting 1" + HDR


class NothingToCompare(RuntimeError):
    """A run crashed, or did not draw through the path it stands for."""


def emission_boxes(normal, overflow):
    """Overflow receivers carry their resolve emission: without it the SSR source keeps the emitter that DI already integrates and the
    two floor regions read about 0.15 too bright."""
    height, width, _ = normal.shape
    means = {}
    for name, (x0, y0, x1, y1) in (("floor-r0.3", (0.38, 0.60, 0.49, 0.97)), ("floor-r0.5", (0.51, 0.60, 0.64, 0.97)), ("frame", (0, 0, 1, 1))):
        box = np.s_[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]
        difference = overflow[box] - normal[box]
        means[name] = difference.mean()
        print(f"{name:<11} mean(overflow-normal) {means[name]:.5f}  mean normal {normal[box].mean():.5f}  max|d| {np.abs(difference).max():.4f}")
    return means


def grid_spheres(normal, overflow):
    """Overflow receivers produce the lobe guide: without it the transport and the composite use the base lobe.  The frame, and a disc of
    70 % of the radius on every sphere of the 5 x 5 grid (radius 0.4, one unit apart, seen from 5.5 at 60 degrees)."""
    difference = np.abs(overflow - normal)
    height, width, _ = normal.shape
    scale = 0.5 * height / (5.5 * math.tan(math.radians(30)))  # pixels per unit
    y, x = np.mgrid[:height, :width]
    regions = {"frame": np.ones((height, width), bool)}
    for row in range(5):
        for column in range(5):
            centre = 0.5 * width + (column - 2) * scale, 0.5 * height - (row - 2) * scale
            regions[f"sphere r{row}c{column}"] = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= (0.4 * 0.7 * scale) ** 2
    means = {name: difference[region].mean() for name, region in regions.items()}
    for name, region in regions.items():
        print(f"{name:<11} mean|overflow-normal| {means[name]:.6f}  max {difference[region].max():.4f}")
    worst = np.max(list(means.values()))  # max() can skip a NaN
    print(f"worst mean |d| {worst:.6f} (limit {LIMIT})")
    return {"worst": worst}


def covered_pixels(normal, overflow):
    """The frame, and the pixels that the scene covers (a channel above 0.01 in either image)."""
    difference = np.abs(overflow - normal)
    covered = np.maximum(normal, overflow).max(axis=2) > 0.01
    frame, scene = difference.mean(), difference[covered].mean()
    print(f"frame   mean|overflow-normal| {frame:.6f}  max {difference.max():.4f}")
    print(f"covered mean|overflow-normal| {scene:.6f}  ({covered.sum()} pixels)")
    print(f"worst {max(frame, scene):.6f} (limit {LIMIT})")
    return {"frame_mean": frame, "covered_mean": scene}


def image_check(statistic):
    def check(files, _):
        images = []
        for file in files:
            width, height, values = pfm.read(file)
            images.append(np.asarray(values, dtype=np.float64).reshape(height, width, 3))
        means = statistic(*images)
        return all(abs(mean) <= LIMIT for mean in means.values()), " ".join(f"{name}={mean:.6f}" for name, mean in means.items())
    return check


GUIDE_WORDS = 20                                                  # sizeof(GPULobeGuide) / 4
GUIDE_DIRECTIONS = {4: "clearcoatNormal", 8: "anisotropyDirection"}  # octahedral, two signed 16-bit halves


def decode_direction(words):
    halves = np.stack([words & 0xFFFF, words >> 16], axis=1).astype(np.uint16).view(np.int16)
    u, v = np.maximum(halves / 32767.0, -1.0).T
    z = 1.0 - np.abs(u) - np.abs(v)
    x = np.where(z < 0, (1 - np.abs(v)) * np.where(u >= 0, 1.0, -1.0), u)
    y = np.where(z < 0, (1 - np.abs(u)) * np.where(v >= 0, 1.0, -1.0), v)
    direction = np.stack([x, y, z], axis=1)
    return direction / np.linalg.norm(direction, axis=1)[:, None]


def guide_check(files, logs):
    """Both runs compare the lobe guide with its CPU reconstruction, and the two guides are the same.  The direction words follow the
    interpolated geometry, which the two paths evaluate in a different order (renderer/lobe_guide_pack.h): they compare by angle."""
    ok = True
    for file, log in zip(files, logs):
        passes, fails = (len(re.findall(rf"LOBE-GUIDE check .* \| {word}", log, re.M)) for word in ("PASS$", "FAIL"))
        print(f"{file.stem}: lobe-guide PASS lines {passes} FAIL lines {fails}")
        ok = ok and passes > 0 and fails == 0
    if files[0].read_bytes() == files[1].read_bytes():
        print(f"guide dumps identical ({files[0].stat().st_size} bytes)")
        return ok, "guides=identical"
    normal, overflow = (np.fromfile(file, dtype=np.uint32) for file in files)
    if normal.size != overflow.size or normal.size % GUIDE_WORDS:
        print(f"guide dumps of {normal.size} and {overflow.size} words are not the same whole records")
        return False, "guides=different"
    normal, overflow = normal.reshape(-1, GUIDE_WORDS), overflow.reshape(-1, GUIDE_WORDS)
    for word in range(GUIDE_WORDS):
        differs = normal[:, word] != overflow[:, word]
        if not differs.any():
            continue
        angle = math.inf
        if word in GUIDE_DIRECTIONS:
            cosine = (decode_direction(normal[differs, word]) * decode_direction(overflow[differs, word])).sum(axis=1)
            angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max())
        print(f"word {word} ({GUIDE_DIRECTIONS.get(word, 'bit-exact')}): {differs.sum()} records differ, max angle {angle:.4f} deg")
        ok = ok and angle <= MAX_ANGLE
    return ok, "guides=different"


# case: (options, the last one takes the output file; default SCENARIO; check)
CASES = {
    "f13_overflow_emission_check": (FRAME + "--bench 6 --reflection-scene rough-emitter --rt on --shadows rt --lighting brute --gi ddgi "
                                    "--reflections ssr" + HDR, None, image_check(emission_boxes)),
    "f15_transport_overflow_check": (MATERIAL + "specular-grid-env --reflections ssr" + MATERIAL_HDR, None, image_check(grid_spheres)),
    "f15_subsurface_overflow_check": (MATERIAL + "{scenario} --reflections off" + MATERIAL_HDR, "subsurface-volumetric-sun", image_check(covered_pixels)),
    # The fallback passes the declared environment and the angular radius of the sun to the shading as the visibility resolve does.
    "f16_overflow_environment_check": (MATERIAL + "{scenario} --reflections off" + MATERIAL_HDR, "roughness-extremes", image_check(covered_pixels)),
    "f15_lobe_guide_overflow_check": (MATERIAL + "{scenario} --reflections ssr --debug-lobe-guide 1 --debug-lobe-guide-dump", "specular-grid-sun", guide_check),
}


def run(command, file, forced):
    """(log, fallback draws) of one run that wrote `file`."""
    file.unlink(missing_ok=True)
    gpu_lock.require_idle()
    log = file.with_suffix(".log")
    with log.open("w") as output:
        code = subprocess.run([*command, file, *(FORCED if forced else []), *os.environ.get("EXTRA_ARGS", "").split()],
                              stdout=output, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    draws = re.findall(r"fallbacks \d+ \(draws (\d+)\)", text)
    frames = re.findall(r"\| overflow frames (\d+) \|", text)
    print(f"{file.stem} exit {code}, overflow frames {frames}, fallback draws {draws}")
    if code != int(forced) or not draws or not frames or (int(frames[-1]) > 0) != forced or not file.is_file():
        raise NothingToCompare(f"{file.stem} exit {code}: see {log}")
    return text, int(draws[-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("outdir", type=pathlib.Path)
    parser.add_argument("scenario", nargs="?")
    args = parser.parse_args(argv)
    options, scenario, check = CASES[args.case]
    if args.scenario and not scenario:
        parser.error(f"{args.case} has one fixture")
    if not (args.binary.is_file() and os.access(args.binary, os.X_OK)):
        parser.error(f"no renderer at {args.binary}")
    command = [args.binary.resolve(), *options.format(scenario=args.scenario or scenario).split()]
    args.outdir.mkdir(parents=True, exist_ok=True)
    files = [args.outdir / (name + (".bin" if check is guide_check else ".pfm")) for name in ("normal", "overflow")]
    try:
        with gpu_lock.hold(blocking=False):
            logs, draws = zip(*(run(command, file, forced) for file, forced in zip(files, (False, True))))
    except gpu_lock.GpuBusy as busy:
        print(busy)
        return 3
    except NothingToCompare as error:
        print(f"{args.case}: CRASH {error}")
        return 4
    same, summary = check(files, logs)
    verdict = "PASS" if same and not any(draws) else "FAIL"
    print(f"{args.case}: {verdict} {summary} draws={draws[0]},{draws[1]}")
    print(verdict)
    return int(verdict == "FAIL")


if __name__ == "__main__":
    sys.exit(main())
