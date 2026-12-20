"""F17 ticket 08d: numpy mirror of the --post-fixture generators (STUB: wrong on purpose)."""

import numpy as np

FIXTURES = ("impulse", "edge", "focus-chart", "motion-bars", "gamut-chart", "impulse-sweep")
NEAR_PLANE = 0.05


def fixture(name, width, height):
    return {
        "color": np.zeros((width, height, 3)),
        "depth": np.zeros((width, height)),
        "motion": np.zeros((width, height, 2)),
        "distance": np.zeros((width, height)),
    }
