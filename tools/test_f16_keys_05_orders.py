#!/usr/bin/env python3
"""Battery attempt 4 (2026-12-04, delegated owner decision D7): tests of OIT-2's evaluator `oit_orders` in tools/f16_keys/05.py,
which judges the creation orders outside decision 12's depth-tie band (the band OIT-1 excludes) and reports the band pixels that
differ.  The reference analysis is replaced by a stub carrying the band (the analysis itself is tested in test_f16_reference.py);
images are written as PFM files by an independent writer.  No GPU process.  Run with numpy (uv ... --with numpy python -I).
"""
import importlib.util
import pathlib
import struct
import sys
import tempfile
import types
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_reference  # noqa: E402
from f16_evaluation import sanitize  # noqa: E402

spec = importlib.util.spec_from_file_location("f16_keys_05", REPO / "tools" / "f16_keys" / "05.py")
K05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K05)

NAME = "oit-planes-4@orders"
ORDERS = ["oit-planes-4", "oit-planes-4@order-reversed", "oit-planes-4@order-shuffle-1"]
DUP = "oit-planes-4/dup=1"
H, W = 4, 6


def write_pfm(path, image):
    """Header 'PF', then rows bottom to top, little-endian float32 (independent of f16_reference.write_pfm)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = b"".join(struct.pack("<%df" % (W * 3), *image[y].reshape(-1)) for y in range(H - 1, -1, -1))
    path.write_bytes(b"PF\n%d %d\n-1.0\n" % (W, H) + body)


class Orders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = pathlib.Path(self.tmp.name)
        self.band = np.zeros((H, W), dtype=bool)
        self.band[1, 2] = True  # one tie-band pixel
        self.saved = f16_reference.analyse
        f16_reference.analyse = lambda snapshot, **kw: types.SimpleNamespace(summary={"exact_tie_pixels": 0}, tie=self.band.copy())
        self.addCleanup(setattr, f16_reference, "analyse", self.saved)
        self.base = np.full((H, W, 3), 0.25, dtype=np.float32)

    def capture(self, key, image):
        folder = self.out / sanitize(key)
        write_pfm(folder / "engine.pfm", image)
        (folder / "snapshot").mkdir(exist_ok=True)
        (folder / "snapshot" / "scene.json").write_text("{}")

    def evaluate(self):
        spec_ = {"needs": [*ORDERS, DUP], "threshold": "oit2"}
        return K05.oit_orders(None, NAME, spec_, self.out / sanitize(NAME))

    def test_a_difference_inside_the_band_is_reported_not_judged(self):
        flipped = self.base.copy()
        flipped[1, 2] = [0.5, 0.25, 0.25]
        dup = self.base.copy()
        dup[3, 5] = [0.75, 0.25, 0.25]
        self.capture(ORDERS[0], self.base)
        self.capture(ORDERS[1], flipped)
        self.capture(ORDERS[2], self.base)
        self.capture(DUP, dup)
        out = self.evaluate()
        self.assertTrue(out["pass"])
        self.assertEqual(out["ulp"], {ORDERS[1]: 0, ORDERS[2]: 0})
        self.assertEqual(out["differing_in_band"], {ORDERS[1]: 1, ORDERS[2]: 0})
        self.assertEqual(out["tie_band_pixels"], 1)
        self.assertTrue(out["controls"]["dup"]["fails_gate"])

    def test_a_difference_outside_the_band_fails_the_gate(self):
        # control: the same one-pixel difference one pixel away from the band is judged
        moved = self.base.copy()
        moved[1, 3] = [0.5, 0.25, 0.25]
        self.capture(ORDERS[0], self.base)
        self.capture(ORDERS[1], self.base)
        self.capture(ORDERS[2], moved)
        self.capture(DUP, self.base)
        out = self.evaluate()
        self.assertFalse(out["pass"])
        self.assertGreater(out["ulp"][ORDERS[2]], 0)
        self.assertEqual(out["differing_in_band"][ORDERS[2]], 0)
        self.assertFalse(out["controls"]["dup"]["fails_gate"])

    def test_an_exact_tie_is_still_a_precondition_failure(self):
        f16_reference.analyse = lambda snapshot, **kw: types.SimpleNamespace(summary={"exact_tie_pixels": 3}, tie=self.band.copy())
        for key in [*ORDERS, DUP]:
            self.capture(key, self.base)
        out = self.evaluate()
        self.assertEqual((out["pass"], out["reason"], out["exact_tie_pixels"]), (False, "precondition", 3))


if __name__ == "__main__":
    unittest.main()
