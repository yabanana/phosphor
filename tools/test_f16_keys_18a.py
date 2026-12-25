#!/usr/bin/env python3
"""F16 ticket 18a (brief 18a1): tests of the key module tools/f16_keys/18a.py (the SHD-1 / SHD-3 keys and the acceptance keys).

K1 the module loads through the real registry and lists exactly the thirteen typed keys, each a `script` key of the wrapper whose rig and
controls the backend's table (tools/f16_blend_ray.py) defines; K2 the gate keys name their controls; K4 the plan mode of
tools/f16_check.py names the keys.

Run offline (also `ctest -R f16_keys_18a_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_18a.py
"""
from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import f16_check  # noqa: E402
import f16_blend_ray as blend  # noqa: E402

# typed from the brief (item 6): key -> (gate, rig, controls)
TYPED = {
    "shd1-coverage@rt": ("SHD-1", "coverage-rt", ["caster-opaque"]),
    "shd1-coverage@rt-apple9": (None, "coverage-rt-apple9", ["caster-opaque"]),
    "shd3-ghost@A": ("SHD-3", "ghost-A", ["tlas-opaque"]),
    "shd3-ghost@B": ("SHD-3", "ghost-B", ["tlas-opaque"]),
    "shd3-ghost@C": ("SHD-3", "ghost-C", ["tlas-opaque"]),
    "blend-ghost-overflow@A": (None, "ghost-A-overflow", ["tlas-opaque"]),
    "blend-ghost-apple9@A": (None, "ghost-A-apple9", ["tlas-opaque"]),
    "blend-ghost-async@A": (None, "ghost-A-async", ["tlas-opaque"]),
    "blend-ghost-transients@A": (None, "ghost-A-transients", ["tlas-opaque"]),
    "blend-ghost-lights@A": (None, "ghost-lights", ["transparency-off"]),
    "blend-ghost-rt-checks@A": (None, "ghost-checks", []),
    "coverage-rt-checks": (None, "coverage-checks", ["rt-corrupt-transform", "rt-corrupt-mask", "rt-corrupt-blas"]),
    "coverage-opaque-twin": (None, "coverage-twin", ["shadows-off"]),
}


def own_keys(registry):
    return {name: spec for name, spec in registry.keys.items() if spec["module"] == "18a"}


class KeyModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = f16_check.load_registry()

    def test_k1_the_module_lists_exactly_the_thirteen_keys(self):
        self.assertIn("18a", self.registry.modules)
        keys = own_keys(self.registry)
        self.assertEqual(sorted(keys), sorted(TYPED))
        self.assertEqual(len(keys), 13)
        for name, (gate, rig, controls) in TYPED.items():
            with self.subTest(key=name):
                spec = keys[name]
                self.assertEqual((spec["kind"], spec["script"], spec["scene"]), ("script", "tools/f16_blend_ray_check.sh", None))
                self.assertEqual((spec["gate"], spec["rig"], spec["controls"]), (gate, rig, controls))
                self.assertTrue(spec["gated"])
                self.assertIn(rig, blend.RIGS)
                self.assertEqual(sorted(blend.RIGS[rig]["controls"]), sorted(spec["controls"]))
                self.assertTrue(blend.plan(rig, None)["arms"])
                for control in spec["controls"]:
                    self.assertTrue(blend.plan(rig, control)["arms"], control)
                self.assertTrue((REPO / spec["script"]).is_file())

    def test_k2_the_gate_keys_name_their_controls(self):
        self.assertEqual(self.registry.keys["shd1-coverage@rt"]["controls"], ["caster-opaque"])
        for name in ("shd3-ghost@A", "shd3-ghost@B", "shd3-ghost@C"):
            self.assertEqual(self.registry.keys[name]["controls"], ["tlas-opaque"])

    def test_k4_the_plan_mode_names_the_keys(self):
        for name, line in (("shd1-coverage@rt", "# shd1-coverage@rt: gate SHD-1"),
                           ("shd1-coverage@rt-apple9", "# shd1-coverage@rt-apple9: gate None")):
            out, err = io.StringIO(), io.StringIO()
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", name])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn(line, out.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main(verbosity=2)
