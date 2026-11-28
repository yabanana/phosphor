#!/usr/bin/env python3
"""Cost driver of F16 ticket 45 (decision 13): the budget table of eleven rows over 01a's tools/f16_band.py.

STUB of the red step of ticket 45: every name exists and returns an inert value; the real driver replaces this file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import battery_pause  # noqa: E402
import f16_archive_metrics  # noqa: E402,F401
import f16_band  # noqa: E402
import gpu_lock  # noqa: E402

MIB = 1048576
EXIT_OK, EXIT_MISSED, EXIT_USAGE, EXIT_CONTROL_UNDETECTED, EXIT_BUSY, EXIT_INTERNAL, EXIT_INVALID, EXIT_VOID = 0, 1, 2, 3, 4, 5, 6, 7
EXIT_INCOMPLETE, EXIT_NO_WINDOW = 8, 75
REST_S, RENDER_TIMEOUT_S, LAYOUT_TIMEOUT_S, VOID_LIMIT = 20.0, 120.0, 270.0, 3
BAND_TIMEOUT_S = 600.0  # f16_band --timeout: one renderer run of a window (f16_band.py:574, :636; its default 1200)
LAYOUT_MIN_CASES = 27   # 25 TEST_CASEs in tests/test_f16_layouts.cpp + 2 in tests/test_rt_payload_pins.cpp
DOCTEST_SUMMARY = r"^\[doctest\] test cases:\s*(\d+) \|\s*(\d+) passed \|\s*(\d+) failed"  # doctest.h ConsoleReporter (setw padding)
SMOKE_FRAMES, SMOKE_WARMUP, XCHECK_FRAMES, XCHECK_WARMUP, OVERFLOW_FRAMES, OVERFLOW_WARMUP = 8, 16, 8, 0, 64, 0
OVERFLOW_ARGS = ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count")  # tools/f16_check.py:61
FAST_STATE_MS, NOISE_DIVISOR, NOISE_RULE_CONFIRMED = 0.030, 3, False
PENDING_ROWS = {"6": "27b"}
DEFAULT_BINARY, DEFAULT_BASE_BINARY = "build/release/phosphor", "build/f16-base/phosphor"
DEFAULT_TESTS_BINARY, DEFAULT_SCRIPT = "build/release/tests/phosphor_tests", "shaders/pipelines.mtl4-json"
LAYOUT_FILTER = "-sf=*test_f16_layouts.cpp,*test_rt_payload_pins.cpp"
F16_PASSES = ("Decal rows", "Decal tile mask", "Opaque depth copy", "Opaque colour pyramid", "Particle step", "Particle order",
              "Particle lighting", "Transparency", "Transparency composite", "Imageblock probe", "Opaque depth copy check",
              "Guide capture signal", "Decal mask snapshot", "Transparency lag copy")  # kPassNames, src/renderer/f16_names.h:37-43
MEASURED_PASSES = ("Transparency", "Transparency composite", "Opaque colour pyramid", "Opaque depth copy", "Particle step",
                   "Particle order", "Particle lighting", "Decal rows", "Decal tile mask")
PAIR = ("Transparency", "Transparency composite")
PARTICLE_PASSES = ("Particle step", "Particle order", "Particle lighting")
RESOLVE_PASSES = ("Material resolve", "Pre-resolve material lighting guides")
BUDGETS = {"1": {"band_ms": 0.10, "abs_ms": 16.67, "allocations": 0}, "2": {"frame_ms": 0.40, "memory_mib": 20},
           "3": {"pane_ms": 1.2}, "4": {"frame_ms": 2.8}, "5": {"pass_ms": 0.50, "memory_mib": 24},
           "6": {"pass_ms": 0.05, "memory_mib": 8, "bytes": 8294400}, "7": {"frame_ms": 1.6},
           "8": {"sim_ms": 0.8, "raster_ms": 1.5, "memory_mib": 12}, "9": {"resolve_ms": 0.6, "mask_ms": 0.05, "memory_mib": 1},
           "10": {"descriptors": 2876, "last_offset_below": 3800000000},
           "11": {"GPUMaterial": 80, "GPUDISurface": 96, "RtPayload": 128, "RtPayloadLite": 16}}
ITEMS = {"1": "Sponza D2 regression band",
         "2": "Transparency pass present, negligible coverage (one 64x64 px blended quad)",
         "3": "Lit blended coverage, per full-screen-equivalent pane at 1080p (RT sun, DDGI, fog)",
         "4": "Fixture \"four panes\" (4 lit blended panes, each 50 % of the screen)",
         "5": "Opaque colour pyramid at 1080p",
         "6": "Opaque depth copy at 1080p (R32F)",
         "7": "Raster glass fixture (one pane, 50 % of the screen, with pyramid)",
         "8": "Particles, 65 536 alive, mean 4x4 px, lit, ordered",
         "9": "Decals, 64 decals covering 25 % of the screen",
         "10": "Pipeline archive",
         "11": "Struct and payload growth"}

COMMON = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt",
          "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--reflections", "off", "--ao", "off",
          "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256",
          "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
RT_OFF = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "csm",
          "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "custom", "--fog", "on", "--post",
          "--upscaler", "native", "--resolution", "1920x1080", "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen",
          "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
TEMPORAL = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off",
            "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--fog", "off", "--post",
            "--upscaler", "temporal", "--resolution", "1920x1080", "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen",
            "--no-ui", "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
SCENES = {"common": COMMON, "rt-off": RT_OFF, "temporal": TEMPORAL}

WINDOWS = {}


def with_frames(tokens, frames, warmup):
    return tuple(tokens)


def arm(name, rig, *extra):
    return {"name": name, "rig": rig, "extra": extra}


def band_run(argv, log_path):
    return EXIT_OK


def run_process(command, log_path, timeout):
    return EXIT_OK


def gpu_hold():
    return gpu_lock.hold(blocking=False)


def battery_rest(first):
    return battery_pause.main(["--low", "40", "--high", "60"] + ([] if first else ["--rest", "120"]))


def battery_state():
    return battery_pause.read()


def evaluate_window(name, attempt_dir):
    return {}, []


def evaluate_xcheck(name, run_dir, dot_path, code=0):
    return {}, []


def evaluate_overflow(run_dir, code=0):
    return {}, []


def main(argv=None):
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
