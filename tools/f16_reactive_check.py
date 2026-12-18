#!/usr/bin/env python3
"""F16 ticket 20a (brief 20a1): the backend of the reactive-mask keys of tools/f16_keys/20a.py (and ticket 33b's `@temporal` item).

  uv run ... python -I tools/f16_reactive_check.py BINARY OUTDIR RIG [--control NAME]     (through tools/f16_reactive_check.sh)

The runner (tools/f16_check.py, kind `script`) starts it while it holds the GPU lock, so this file takes none.  RIG:
  pane              MetalFX temporal: the pane-room mask against max(existing, min(1 - prod T, 0.9)) outside the 2-pixel band; `existing` is the
                    mask of the /bg=1 twin.  Control reactive-off.
  pane-denoised     MetalFX temporal denoised: 1 on the panes, the /bg=1 mask elsewhere; void unless the denoised scaler is ready.
  pane-native       native: no "Reactive mask with transparents" in the graph dump and the mask equals the /bg=1 mask.  Control temporal.
  pane-graph        no depth and no motion write by "Transparency" / "Transparency composite" in the graph dump.  Control opaque-pass.
  pane-overflow     the forced-overflow mask equals the plain meshlet run's.  Control reactive-off.
  pane-apple9       pane under --force-family apple9 against its own forced /bg=1 twin.  Control reactive-off.
  pane-async        the mask with --debug-async-compute equals the plain run's.  Control reactive-off.
  pane-transients   the mask with --debug-graph-transients equals the plain run's.  Control reactive-off.
  particles-sparse  ticket 33b: alpha-particle pixels within 1/255 of max(existing, min(1 - prod T, 0.9)), additive-only pixels keep the mask.
                    Control reactive-off.

Exit status: 0 gate met, 1 gate failed, 2 usage, 3 invalid run (ANY exception after the argument checks included, a failed write of summary.json
included).  Budget 270 s per invocation, 120 s per renderer process, a busy GPU is refused.  Every file under OUTDIR; summary.json is written
for 0, 1 and 3.  The backend never creates OUTDIR/snapshot: the engine refuses an existing export destination.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys
import time
import typing

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
BUDGET_SECONDS = 270  # below the runner's 300 s backend timeout (tools/f16_check.py --timeout)
RUN_TIMEOUT_SECONDS = 120  # one renderer process
WIDTH, HEIGHT = 1280, 720  # ticket 20a "Fixtures"; the capture is the render extent (render scale 1)
FRAMES, CAPTURE_FRAME = 16, 15  # ticket 20a "Fixtures"
PARTICLE_FRAMES, PARTICLE_FRAME = 120, 119  # tools/f16_particle_image_check.py:63 IMAGE_FRAMES / IMAGE_CHECK_FRAME (brief 33a1)
STEP = 1.0 / 255.0  # one R8Unorm step: ticket 20a's bound, and ticket 33b's for the particle item
TEMPORAL_LIMIT = 0.9  # TRANSPARENCY_REACTIVE_LIMIT (src/renderer/gpu_types.h, ticket 02)
COVERAGE_FLOOR = 2.0 ** -11  # ticket 33b round 1 (M9 / N10): the particle check is limited to 1 - prod T >= 2^-11
BAND = 2  # ticket 20a: the band around the pane edges, pixels
RESOURCE = "Reactive mask with transparents"  # brief 20a item 2 (d)
PANE_SCENE, PANE_BACKGROUND = "pane-room", "pane-room/bg=1"
PARTICLE_SCENE = "particles-image-sparse"
CAMERA_POSITION, CAMERA_TARGET, FOV_Y_DEGREES = (0.0, 1.6, 4.5), (0.0, 1.2, 0.0), 60.0  # brief 20a item 5: pane-room's camera
PANE_A = ((0.0, 1.2, 0.0), 0.0, 1.0, 0.75)  # (centre, yaw in degrees about +y, half width, half height)
PANE_B = ((1.2, 1.2, -1.0), -30.0, 0.75, 0.75)
ONE_MINUS_T = (0.0, 0.5, 0.8, 0.9)  # by label: 0 none, 1 A only (1 - 0.5), 2 B only (1 - 0.2), 3 A over B (1 - 0.5 x 0.2)
REACTIVE_OFF = ("--debug-transparency-corrupt", "reactive-off")  # ticket 03's control
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")  # src/main.cpp:67: the process prints `EXIT <code>` last
USAGE = "usage: f16_reactive_check.py BINARY OUTDIR RIG [--control NAME]"
MODE_TOKENS = {
    "temporal": ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                 "--lighting-denoise", "off", "--post", "--upscaler", "temporal"),
    "native": ("--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
               "--lighting-denoise", "off", "--post", "--upscaler", "native"),
    "denoised": ("--rt", "on", "--shadows", "rt", "--lighting", "clustered", "--gi", "off", "--reflections", "off", "--ao", "off",
                 "--lighting-denoise", "metalfx", "--metalfx-native-diagnostic", "--post", "--upscaler", "native", "--atmosphere", "off",
                 "--fog", "off", "--clouds", "off"),
}
RIGS = {
    "pane": {"kind": "pane", "mode": "temporal", "extra": (), "controls": ("reactive-off",)},
    "pane-denoised": {"kind": "denoised", "mode": "denoised", "extra": (), "controls": ("reactive-off",)},
    "pane-native": {"kind": "native", "mode": "native", "extra": (), "controls": ("temporal",)},
    "pane-graph": {"kind": "graph", "mode": "temporal", "extra": (), "controls": ("opaque-pass",)},
    "pane-overflow": {"kind": "equal", "mode": "temporal", "extra": tuple(f16_check.OVERFLOW_ARGS), "controls": ("reactive-off",)},
    "pane-apple9": {"kind": "pane", "mode": "temporal", "extra": ("--force-family", "apple9"), "controls": ("reactive-off",)},
    "pane-async": {"kind": "equal", "mode": "temporal", "extra": ("--debug-async-compute",), "controls": ("reactive-off",)},
    "pane-transients": {"kind": "equal", "mode": "temporal", "extra": ("--debug-graph-transients",), "controls": ("reactive-off",)},
    "particles-sparse": {"kind": "particles", "mode": "temporal", "extra": (), "controls": ("reactive-off",)},
}


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


class Result(typing.NamedTuple):
    returncode: typing.Optional[int]
    text: str
    report: typing.Optional[dict]


# --- the commands (brief 20a1 item 1) ----------------------------------------------------------------------------------------------------

def head(binary, scene, mode, frames=FRAMES):
    return [str(binary), "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", *MODE_TOKENS[mode], "--resolution", f"{WIDTH}x{HEIGHT}", "--frames", str(frames), "--warmup", "0",
            "--fixed-timestep", "--lighting-seed", "1", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on"]


def pane_command(binary, outdir, mode, background=False, extra=(), graph=False):
    out = pathlib.Path(outdir)
    command = head(binary, PANE_BACKGROUND if background else PANE_SCENE, mode) + list(extra) + [
        "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(CAPTURE_FRAME), "--capture-linear-signal", "reactive",
        "--report", str(out / "report.json")]
    return command + (["--dump-graph", str(out / "graph.dot")] if graph else [])


def particle_command(binary, outdir, extra=()):
    out = pathlib.Path(outdir)
    frame = str(PARTICLE_FRAME)
    return head(binary, PARTICLE_SCENE, "temporal", PARTICLE_FRAMES) + list(extra) + [
        "--particle-capacity", "4096", "--particle-sort", "on", "--debug-particles", str(PARTICLE_FRAMES), "--debug-particles-dump",
        str(out / "dump"), "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", frame, "--capture-linear-signal",
        "reactive", "--export-reference", str(out / "snapshot"), "--export-reference-frame", frame, "--report", str(out / "report.json")]


def particle_background_command(binary, outdir):
    out = pathlib.Path(outdir)
    return head(binary, PARTICLE_SCENE, "temporal", PARTICLE_FRAMES) + [
        "--particles", "off", "--capture-linear", str(out / "engine.pfm"), "--capture-linear-frame", str(PARTICLE_FRAME),
        "--capture-linear-signal", "reactive", "--report", str(out / "report.json")]


# --- the analytic pane reference (item 2) ------------------------------------------------------------------------------------------------

def camera_basis():
    """(position, forward, right, up, scale) of pane-room's camera: right = normalise(cross(forward, +y)), up = cross(right, forward),
    scale = HEIGHT / (2 tan(fov / 2)) pixels per unit of the image plane (as tools/f16_particles_reference.py _basis)."""
    c = CAMERA_POSITION
    d = tuple(t - p for t, p in zip(CAMERA_TARGET, c))
    n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    f = (d[0] / n, d[1] / n, d[2] / n)
    rx, rz = -f[2], f[0]
    rn = math.sqrt(rx * rx + rz * rz)
    r = (rx / rn, 0.0, rz / rn)
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
    return c, f, r, u, HEIGHT / (2.0 * math.tan(math.radians(FOV_Y_DEGREES / 2.0)))


def pane_labels(width=WIDTH, height=HEIGHT):
    """(height, width) uint8, top row first: bit 1 when pane A contains the point where the ray through the pixel centre (column + 0.5,
    row + 0.5) meets its plane in front of the camera, bit 2 for pane B (the jitter is not modelled: BAND covers it)."""
    c, f, r, u, scale = camera_basis()
    x = (np.arange(width, dtype=np.float64)[None, :] + 0.5 - width / 2.0) / scale
    y = (height / 2.0 - (np.arange(height, dtype=np.float64)[:, None] + 0.5)) / scale
    d = [f[k] + x * r[k] + y * u[k] for k in range(3)]
    labels = np.zeros((height, width), dtype=np.uint8)
    for bit, (centre, yaw, hx, hy) in ((1, PANE_A), (2, PANE_B)):
        a = math.radians(yaw)
        ax, ay, n = (math.cos(a), 0.0, -math.sin(a)), (0.0, 1.0, 0.0), (math.sin(a), 0.0, math.cos(a))
        den = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
        num = (centre[0] - c[0]) * n[0] + (centre[1] - c[1]) * n[1] + (centre[2] - c[2]) * n[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / den
        q = [c[k] + t * d[k] - centre[k] for k in range(3)]
        inside = ((np.abs(den) >= 1e-12) & (t > 0.0) & (np.abs(q[0] * ax[0] + q[1] * ax[1] + q[2] * ax[2]) <= hx)
                  & (np.abs(q[0] * ay[0] + q[1] * ay[1] + q[2] * ay[2]) <= hy))
        labels |= np.where(inside, bit, 0).astype(np.uint8)
    return labels


def band_mask(labels, radius=BAND):
    """True where the (2 radius + 1)^2 window, clipped at the image border, holds a label other than the pixel's own."""
    h, w = labels.shape
    padded = np.pad(labels.astype(np.int16), radius, constant_values=-1)
    band = np.zeros((h, w), dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            window = padded[dy:dy + h, dx:dx + w]
            band |= (window != -1) & (window != labels)
    return band


# --- the judges and the graph (item 3) ---------------------------------------------------------------------------------------------------

def read_mask(path):
    """The reactive capture as float64 (HEIGHT, WIDTH): the scalar signal replicated to RGB (src/platform/metal/linear_capture.cpp:193)."""
    try:
        image = ref.read_pfm(path)
    except (OSError, ValueError) as error:
        raise InvalidRun(f"cannot read {path}: {error}") from error
    if not (np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(image[..., 0], image[..., 2])):
        raise InvalidRun(f"{path}: the three channels differ (the reactive capture replicates R)")
    if image.shape[:2] != (HEIGHT, WIDTH):
        raise InvalidRun(f"{path}: shape {image.shape[:2]}, expected {(HEIGHT, WIDTH)}")
    return image[..., 0].astype(np.float64)


def outside_counts(labels, band):
    return {str(value): int(((labels == value) & ~band).sum()) for value in range(4)}


def temporal_judge(mask, existing, labels, band):
    keep = ~band
    covered = keep & (labels > 0)
    if not covered.any():
        raise InvalidRun("void: no pane pixel outside the band")
    expected = np.maximum(existing, np.minimum(np.asarray(ONE_MINUS_T)[labels], TEMPORAL_LIMIT))
    error = np.abs(mask - expected)
    worst = float(error[keep].max())
    return {"met": worst <= STEP, "max_error": worst, "failing": int((keep & (error > STEP)).sum()), "pane_pixels": int(covered.sum()),
            "band_pixels": int(band.sum()), "per_label": outside_counts(labels, band)}


def denoised_judge(mask, existing, labels, band):
    keep = ~band
    covered = keep & (labels > 0)
    if not covered.any():
        raise InvalidRun("void: no pane pixel outside the band")
    others = keep & (labels == 0)
    not_one = int((mask[covered] != 1.0).sum())
    changed = int((mask[others] != existing[others]).sum())
    return {"met": not_one == 0 and changed == 0, "not_one": not_one, "changed": changed, "pane_pixels": int(covered.sum()),
            "band_pixels": int(band.sum())}


def exact_judge(candidate, reference):
    differing = int((candidate != reference).sum())
    return {"met": differing == 0, "differing": differing, "pixels": int(np.asarray(candidate).size)}


# graph_dump's format: src/rendergraph/graph_dump.cpp:255-282 (pass), :316-353 (resource version), :357-381 (read / write edge), :383-391 (event)
PASS_NODE = re.compile(r'^\s*p(\d+) \[shape=box, label="(.*?)\\n', re.M)
RESOURCE_NODE = re.compile(r'^\s*r(\d+)_v\d+ \[shape=ellipse, label="(.*?)@\d+\\n', re.M)
READ_EDGE = re.compile(r'^\s*r(\d+)_v\d+ -> p(\d+) \[label="([^"]*)"', re.M)
WRITE_EDGE = re.compile(r'^\s*p(\d+) -> r(\d+)_v\d+ \[label="([^"]*)"', re.M)


def parse_graph(text):
    """{"passes": {id: name}, "resources": {id: name}, "reads": [(resource, pass, label)], "writes": [(pass, resource, label)]}."""
    passes = {int(m.group(1)): m.group(2) for m in PASS_NODE.finditer(text)}
    resources = {int(m.group(1)): m.group(2) for m in RESOURCE_NODE.finditer(text)}
    reads = [(resources.get(int(m.group(1))), passes.get(int(m.group(2))), m.group(3)) for m in READ_EDGE.finditer(text)]
    writes = [(passes.get(int(m.group(1))), resources.get(int(m.group(2))), m.group(3)) for m in WRITE_EDGE.finditer(text)]
    return {"passes": passes, "resources": resources, "reads": reads, "writes": writes}


def graph_judge(parsed, passes, need_depth_read):
    names = set(parsed["passes"].values())
    for name in passes:
        if name not in names:
            raise InvalidRun(f"the graph has no pass {name!r}")
    forbidden = [[p, r] for (p, r, _) in parsed["writes"] if p in passes and r in ("Depth", "Motion pixels")]
    depth_read = any(r == "Depth" and p == "Transparency" and label.startswith("DepthRead") for (r, p, label) in parsed["reads"])
    reactive_written = any(p == "Transparency composite" and r == RESOURCE for (p, r, _) in parsed["writes"])
    return {"met": not forbidden and (depth_read or not need_depth_read), "forbidden_writes": forbidden, "depth_read": depth_read,
            "reactive_written": reactive_written}


def native_judge(parsed, mask, existing):
    in_graph = RESOURCE in parsed["resources"].values()
    differing = int((mask != existing).sum())
    return {"met": not in_graph and differing == 0, "resource_in_graph": in_graph, "differing": differing}


# --- the particle transmittance (item 4) -------------------------------------------------------------------------------------------------

def particle_coverage(dump, camera):
    """(alpha, covered, rim, transmittance), (H, W) each: the pixels an alpha particle covers, any particle covers, the crossed-pixel rim
    band (tools/f16_particles_reference.py render's rim_mask), and the float64 product of the covering particles' transmittances --
    render's model: a drawn particle covers the pixels whose centre lies inside its disc (r2 < 1), alpha a = tint.a (1 - r2)^2,
    transmittance 1 for an additive emitter, 1 - a otherwise.  The product does not depend on the order."""
    width, height = int(camera["width"]), int(camera["height"])
    scr = ref.screen(dump, camera)
    look = ref.look(dump)
    alpha = np.zeros((height, width), dtype=bool)
    covered = np.zeros((height, width), dtype=bool)
    rim = np.zeros((height, width), dtype=bool)
    transmittance = np.ones((height, width), dtype=np.float64)
    for k in range(len(dump["pool"])):
        if not scr["drawn"][k]:
            continue
        cx, cy, rad = float(scr["cx"][k]), float(scr["cy"][k]), float(scr["radius_px"][k])
        if not rad > 0.0:
            continue
        x0, x1 = max(0, math.floor(cx - rad - 2.0)), min(width, math.ceil(cx + rad + 2.0))
        y0, y1 = max(0, math.floor(cy - rad - 2.0)), min(height, math.ceil(cy + rad + 2.0))
        if x0 >= x1 or y0 >= y1:
            continue
        ix, iy = np.arange(x0, x1), np.arange(y0, y1)
        u = ((ix + 0.5 - cx) / rad)[None, :]
        v = ((iy + 0.5 - cy) / rad)[:, None]
        r2 = u * u + v * v
        inside = r2 < 1.0
        a = float(look["tint"][k][3]) * np.where(inside, (1.0 - r2) ** 2, 0.0)
        t = np.ones_like(a) if bool(look["additive"][k]) else 1.0 - a
        box = (slice(y0, y1), slice(x0, x1))
        transmittance[box] *= np.where(inside, t, 1.0)
        covered[box] |= inside
        if not bool(look["additive"][k]):
            alpha[box] |= inside
        dxn = np.maximum(np.maximum(ix - cx, cx - (ix + 1)), 0.0)[None, :]
        dyn = np.maximum(np.maximum(iy - cy, cy - (iy + 1)), 0.0)[:, None]
        dxf = np.maximum(np.abs(ix - cx), np.abs(ix + 1 - cx))[None, :]
        dyf = np.maximum(np.abs(iy - cy), np.abs(iy + 1 - cy))[:, None]
        rim[box] |= (np.hypot(dxn, dyn) <= rad) & (rad <= np.hypot(dxf, dyf))
    return alpha, covered, rim, transmittance


def particle_judge(mask, existing, alpha, covered, rim, transmittance):
    one_minus = 1.0 - transmittance
    alpha_roi = alpha & ~rim & (one_minus >= COVERAGE_FLOOR)
    additive_roi = covered & ~alpha & ~rim
    if not alpha_roi.any():
        raise InvalidRun("void: no alpha-particle pixel in the region of interest")
    if not additive_roi.any():
        raise InvalidRun("void: no additive-only pixel in the region of interest")
    expected = np.maximum(existing, np.minimum(one_minus, TEMPORAL_LIMIT))
    worst = float(np.abs(mask - expected)[alpha_roi].max())
    changed = int((mask[additive_roi] != existing[additive_roi]).sum())
    return {"met": worst <= STEP and changed == 0, "max_error": worst, "alpha_pixels": int(alpha_roi.sum()),
            "additive_pixels": int(additive_roi.sum()), "additive_changed": changed}


# --- one renderer process (copies of tools/f16_particle_image_check.py) ----------------------------------------------------------------------

def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def read_report_file(folder):
    try:
        document = f16_check.read_report(folder)
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def run_renderer(command, folder, deadline, timeout):
    """One renderer process into `folder`: refused when another GPU process runs or the budget is spent."""
    folder = pathlib.Path(folder)
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"another GPU process is running ({', '.join(busy)})")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"the {BUDGET_SECONDS} s budget of the invocation is exhausted")
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "engine.log"
    returncode = None
    with log.open("wb") as output:
        try:
            returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=min(timeout, remaining),
                                        check=False).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    return Result(returncode, log.read_text(errors="replace"), read_report_file(folder))


def process_problems(result):
    """Why a renderer process is not valid evidence, whatever its rig (empty list = valid)."""
    if result.returncode is None:
        return [f"the renderer timed out"]
    if result.returncode < 0:
        return [f"return code {result.returncode}, expected 0 (killed by signal {-result.returncode})"]
    problems = []
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in result.text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != result.returncode:
        problems.append(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {result.returncode}")
    if result.returncode != 0:
        problems.append(f"return code {result.returncode}, expected 0")
    draws = f16_check.fallback_draws(result.text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if result.report is None:
        problems.append("no readable report.json")
    return problems


def deferred_draws(report):
    return ((report or {}).get("transparency") or {}).get("deferred_draws")


def deferred_problems(report):
    value = deferred_draws(report)
    if value is None:
        return []
    if not is_count(value) or value > 0:
        return [f"transparency.deferred_draws is {value!r}: a skipped particle draw is not the engine's image"]
    return []


def missing_files(base, names):
    missing = [name for name in names if not (pathlib.Path(base) / name).is_file()]
    return [f"missing: {', '.join(missing)}"] if missing else []


# --- the rigs (item 5) -------------------------------------------------------------------------------------------------------------------

def new_summary(rig, control):
    return {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "commands": [], "returncodes": [], "judge": None}


def launch(command, folder, deadline, summary):
    result = run_renderer(command, folder, deadline, RUN_TIMEOUT_SECONDS)
    summary["commands"].append([str(token) for token in command])
    summary["returncodes"].append(result.returncode)
    return result


def run_problems(result, folder, present=None, forced_overflow=False, files=("engine.pfm",)):
    """Process validity of one run; `present` = the expected transparency.pass_present (None: not checked)."""
    if forced_overflow:  # the forced-overflow candidate exits 1 by design (tools/f16_check.py overflow_problems)
        problems = list(f16_check.overflow_problems(result.returncode, result.text, result.report, frames=FRAMES))
        draws = f16_check.fallback_draws(result.text)
        if draws is None or draws > 0:
            problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
        if result.report is None:
            problems.append("no readable report.json")
    else:
        problems = process_problems(result)
    if present is not None and result.report is not None:
        value = (result.report.get("transparency") or {}).get("pass_present")  # src/diagnostics/bench_report.cpp:221
        if value is not present:
            problems.append(f"transparency.pass_present is {value!r}, expected {present}")
    return problems + missing_files(folder, files)


def apple9_problem(result):
    capabilities = ((result.report or {}).get("hardware") or {}).get("effective_capabilities")  # bench_report.cpp:354
    return [] if "apple9" in str(capabilities).lower() else [f"hardware.effective_capabilities {capabilities!r} does not name apple9"]


def denoised_problem(result):
    lighting = (result.report or {}).get("lighting") or {}
    effective, frames = lighting.get("denoise_effective"), lighting.get("denoise_native_encoded_frames")  # bench_report.cpp:201, :204
    if effective == "metalfx" and is_count(frames) and frames >= 1:
        return []
    return [f"void: the MetalFX denoised scaler is not ready (lighting.denoise_effective {effective}, denoise_native_encoded_frames {frames})"]


def capture_pair(binary, out, rig, control, summary, deadline, background):
    """The candidate (into `out`) and its reference run: the /bg=1 twin (`out/background`, same mode and extras) or, for the `equal` kind, the plain
    run (`out/plain`, no variant argument, never the control).  Returns (candidate result, reference result)."""
    spec = RIGS[rig]
    kind, mode, extra = spec["kind"], spec["mode"], tuple(spec["extra"])
    off = REACTIVE_OFF if control == "reactive-off" else ()
    if kind == "native" and control == "temporal":
        mode = "temporal"
    out = pathlib.Path(out)
    other_folder = out / ("background" if background else "plain")
    graph = kind == "native"
    candidate = launch(pane_command(binary, out, mode, extra=extra + tuple(off), graph=graph), out, deadline, summary)
    if background:
        other = launch(pane_command(binary, other_folder, mode, background=True, extra=extra), other_folder, deadline, summary)
    else:
        other = launch(pane_command(binary, other_folder, mode), other_folder, deadline, summary)
    forced = kind == "equal" and extra == tuple(f16_check.OVERFLOW_ARGS)
    problems = []
    if kind == "denoised":
        problems += list(dict.fromkeys(denoised_problem(candidate) + denoised_problem(other)))
    problems += [f"candidate: {p}" for p in run_problems(candidate, out, True, forced, ("engine.pfm", "graph.dot") if graph else ("engine.pfm",))]
    problems += [f"{other_folder.name}: {p}" for p in run_problems(other, other_folder, not background)]
    if "--force-family" in extra:
        problems += [f"candidate: {p}" for p in apple9_problem(candidate)] + [f"{other_folder.name}: {p}" for p in apple9_problem(other)]
    if problems:
        raise InvalidRun("; ".join(problems))
    return candidate, other


def verdict(judge, control):
    """(exit, reason): a gate run is met when the judge is; a control run must fail the gate."""
    if control is None:
        failing = ", ".join(f"{key} {value}" for key, value in judge.items() if key != "met")
        return (EXIT_MET, "") if judge["met"] else (EXIT_FAILED, failing)
    return (EXIT_MET, "the control did not discriminate") if judge["met"] else (EXIT_FAILED, "the control fails the gate, as it must")


def run_rig(binary, outdir, rig, control, summary):
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + BUDGET_SECONDS
    spec = RIGS[rig]
    kind = spec["kind"]
    if kind in ("pane", "denoised", "native", "equal"):
        candidate, other = capture_pair(binary, out, rig, control, summary, deadline, background=kind != "equal")
        mask, existing = read_mask(out / "engine.pfm"), read_mask(out / ("plain" if kind == "equal" else "background") / "engine.pfm")
        if kind in ("pane", "denoised"):
            labels = pane_labels()
            band = band_mask(labels)
            summary["labels"] = outside_counts(labels, band)
            judge = (temporal_judge if kind == "pane" else denoised_judge)(mask, existing, labels, band)
        elif kind == "native":
            judge = native_judge(parse_graph((out / "graph.dot").read_text()), mask, existing)
        else:
            judge = exact_judge(mask, existing)
    elif kind == "graph":
        result = launch(pane_command(binary, out, "temporal", graph=True), out, deadline, summary)
        problems = run_problems(result, out, True, False, ("engine.pfm", "graph.dot"))
        if problems:
            raise InvalidRun("; ".join(problems))
        parsed = parse_graph((out / "graph.dot").read_text())
        if control == "opaque-pass":  # ticket 20a's control: the opaque raster pass writes Depth (brief 20a1 R6)
            judge = graph_judge(parsed, ("Visibility opaque A",), False)
        else:
            judge = graph_judge(parsed, ("Transparency", "Transparency composite"), True)
    elif kind == "particles":
        off = REACTIVE_OFF if control == "reactive-off" else ()
        background = out / "background"
        image = launch(particle_command(binary, out, extra=off), out, deadline, summary)
        other = launch(particle_background_command(binary, background), background, deadline, summary)
        frame = PARTICLE_FRAME
        problems = [f"image: {p}" for p in process_problems(image) + deferred_problems(image.report)]
        problems += [f"image: {p}" for p in missing_files(out, [f"dump/pool-{frame}.bin", f"dump/pool-{frame}.json", f"dump/order-{frame}.bin",
                                                                "snapshot/scene.json", "engine.pfm"])]
        problems += [f"background: {p}" for p in process_problems(other) + missing_files(background, ["engine.pfm"])]
        if other.report is not None and ((other.report.get("particles") or {}).get("effective")) is True:
            problems.append("background: report.particles.effective is true under --particles off")
        if problems:
            raise InvalidRun("; ".join(problems))
        try:
            dump = ref.read_dump(out / "dump", frame)
            camera = ref.read_camera(out / "snapshot")
        except ref.ReferenceRefused as error:
            raise InvalidRun(f"the particle reference refuses the run: {error}") from error
        mask, existing = read_mask(out / "engine.pfm"), read_mask(background / "engine.pfm")
        if (int(camera["height"]), int(camera["width"])) != mask.shape:
            raise InvalidRun(f"the snapshot camera is {camera['width']} x {camera['height']}, the capture {mask.shape[1]} x {mask.shape[0]}")
        judge = particle_judge(mask, existing, *particle_coverage(dump, camera))
    else:
        raise InvalidRun(f"unknown rig kind {kind!r}")
    summary["judge"] = judge
    return verdict(judge, control)


# --- the command line (copies of the model's) --------------------------------------------------------------------------------------------

def plain(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2, default=plain) + "\n")


def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments = list(argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in RIGS:
        return f"unknown rig {rig!r} (one of {', '.join(RIGS)})"
    if control is not None and control not in RIGS[rig]["controls"]:
        return f"the control {control!r} is not defined for the rig {rig} (its controls: {', '.join(RIGS[rig]['controls'])})"
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control


def one_line(text):
    return " ".join(str(text).split())


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    summary = new_summary(rig, control)
    run_error = write_error = None
    try:
        verdict_code, reason = run_rig(binary, outdir, rig, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of this script is an invalid run, never a failed gate (exit 1)
        verdict_code = EXIT_INVALID
        reason = run_error = str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
    reason = one_line(reason)
    summary["exit"], summary["reason"] = verdict_code, reason
    try:
        write_summary(outdir, summary)
    except Exception as error:  # noqa: BLE001 - a failed write is an invalid run too
        write_error = f"cannot write summary.json: {type(error).__name__}: {error}"
        verdict_code = EXIT_INVALID
    problems = ([f"invalid run: {one_line(run_error)}"] if run_error else []) + ([one_line(write_error)] if write_error else [])
    if problems:
        print(f"reactive rig {rig}: " + "; ".join(problems), file=sys.stderr)
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict_code]
    print(f"reactive rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict_code


if __name__ == "__main__":
    sys.exit(main())
