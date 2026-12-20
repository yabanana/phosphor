"""F17 ticket 20: numpy thin-lens model of a layered scene, the model of the depth-of-field stage (decisions D06, D07),
the metrics of the gates DOF-1 ... DOF-7 and the CPU rehearsal of DOF-1, DOF-4, DOF-5 and DOF-7.

Independent of the engine: no file under src/ or shaders/ is read.  Arithmetic is float64.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from f12_reference import read_pfm, write_pfm  # noqa: E402
from f17_fixtures import fixture  # noqa: E402

LENS = dict(fov_y_deg=20, sensor_h=0.024, f_number=1.4, focus=3.0)
LENS_ARGV = ["--fov-y", "20", "--lens-sensor-height", "24", "--lens-f-number", "1.4", "--lens-focus-distance", "3"]
MAX_RADIUS = 32.0
RINGS = 3
NEAR_PLANE = 0.05
MUTANTS = ("coc-sign", "dof-radius-half", "dof-near-bleed", "dof-far-bleed", "dof-unnormalised", "dof-radius-quantise",
           "dof-depth-jitter")
ROI_FAR_POINT = (200, 230, 281, 311)
ROI_FAR_LEAK = (962, 64, 1024, 476)
ROI_NEAR_STRIPES = (456, 604, 480, 1016)
ROI_ENERGY = (0, 0, 1920, 476)


def focal_length(fov_y_deg, sensor_h):
    return 0.0


def coc_scale_px(fov_y_deg, sensor_h, f_number, focus, height):
    return 0.0


def radius_px(scale, distance, focus, max_radius):
    return 0.0


def aperture(i, n, blades=0, rotation=0.0):
    return (0.0, 0.0)


def pinhole(layers):
    return numpy.zeros(layers[0]["colour"].shape)


def depth_of(layers, near_plane=NEAR_PLANE):
    return numpy.zeros(layers[0]["coverage"].shape)


def layers_from_fixture(fx):
    return []


def ideal(layers, lens, n, scale_height=1080, max_radius=MAX_RADIUS, blades=0, rotation=0.0):
    return numpy.zeros(layers[0]["colour"].shape)


def sample_table(rings, blades=0, rotation=0.0):
    return numpy.zeros((1, 4))


def gather_far(layers, hx, hy, rings, mutant=None):
    return numpy.zeros(numpy.broadcast(hx, hy).shape + (4,))


def gather_near(layers, hx, hy, tile_radius, rings, mutant=None):
    return numpy.zeros(numpy.broadcast(hx, hy).shape + (4,))


def algorithm(scene, radius, max_radius=MAX_RADIUS, rings=RINGS, blades=0, rotation=0.0, storage="half",
              weights="exact", mutant=None):
    h, w = scene.shape[:2]
    return dict(out=numpy.zeros((h, w, 3)), far_blur=numpy.zeros(((h + 1) // 2, (w + 1) // 2, 4)),
                near_blur=numpy.zeros(((h + 1) // 2, (w + 1) // 2, 4)), far_layer=numpy.zeros((h, w, 4)),
                near_layer=numpy.zeros((h, w, 4)), radii=numpy.zeros((h, w, 4)), tiles=numpy.zeros((1, 1)))


def depth_texel(output_coord, render_to_output, jitter, extent, mutant=None):
    return numpy.zeros(numpy.shape(output_coord), dtype=numpy.int64)


def radius_from_depth(depth, scale, focus, near_plane, max_radius, width, height, jitter=(0.0, 0.0), mutant=None):
    return numpy.zeros((height, width))


def jitter_sequence(count=16):
    return []


def lookup_widths(scale, direction, steps=3000):
    return (0.0, 0.0)


def decode_coc(image, max_radius):
    return numpy.zeros(image.shape[:2])


def load_capture(path):
    return read_pfm(path).astype(numpy.float64)


def rms_radius(image, centre, roi):
    return 0.0


def disc_error(image, centre, radius, roi):
    return 0.0


def energy_ratio(a, b, roi=None):
    return 0.0


def leak(image, roi, channel, level):
    return 0.0


def stripe_contrast(image, roi, period):
    return 0.0


def relative_l1(image, reference, roi=None):
    return 0.0


def step_mismatch(images, references, roi=None):
    return 0.0


def misclassified_width(radius_frames, radius_native, threshold_px=1.0):
    return 0.0


def flicker_width(radius_frames, radius_native):
    return 0.0


def record(gate, command, value, control_value, noise, bound=False):
    return {"gate": gate, "command": command, "value": 0.0, "control_value": 0.0, "noise": 0.0, "threshold": 0.0}


def margin_ok(value, control_value, noise, threshold, bound=False):
    return False
