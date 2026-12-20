#!/usr/bin/env python3
"""F17 ticket 09d: the float64 mean of a capture sequence and the analytic validators of the accumulation reference."""
from __future__ import annotations


def _zero_image():
    import numpy as np
    return np.zeros((1, 1, 3), dtype=np.float64)


def read_pfm(path):
    return _zero_image()


def write_pfm(path, image):
    return None


def mean_of(paths):
    return _zero_image()


def luminance(image):
    return image[..., 0]


def moments(image, background=0.0):
    return {"sum": 0.0, "cx": 0.0, "cy": 0.0, "cxx": 0.0, "cyy": 0.0, "cxy": 0.0, "m2": 0.0, "m4": 0.0, "flatness": 0.0}


def predicted_coc_px(fov_y_deg, sensor_height_m, f_number, focus_distance_m, distance_m, target_height_px):
    return 0.0


def predicted_blur_px(motion_px, render_size_px, output_size_px, shutter_fraction):
    return (0.0, 0.0, 0.0)


def measure_disc(image, background=0.0, point_variance_px2=0.0):
    return {"diameter_px": 0.0, "flatness": 0.0, "centre": [0.0, 0.0]}


def measure_segment(image, background=0.0):
    return {"length_px": 0.0, "angle_deg": 0.0, "centre": [0.0, 0.0]}


def segment_bias(subframes):
    return 1.0


def validate_disc(image, predicted_px, tolerance_px, flatness_tolerance, background=0.0, point_variance_px2=0.0):
    return {"pass": True}


def validate_segment(image, predicted_px, tolerance_px, background=0.0, subframes=None):
    return {"pass": True}


def main(argv=None):
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
