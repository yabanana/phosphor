#!/usr/bin/env python3
"""F16 ticket 18b (brief 18b1): tests of the key module tools/f16_keys/18b.py (the SHD-2 keys and the acceptance keys of the CSM rules of
blended casters).

K1 the module loads through the real registry and lists exactly the six typed keys, each a `script` key of the wrapper whose rig and
controls the backend's table (tools/f16_blend_ray.py) defines; K2 the gate key names its control; K4 the plan mode of
tools/f16_check.py names the keys.

Run offline (also `ctest -R f16_keys_18b_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_18b.py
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

# typed from the brief (item 4): key -> (gate, rig, controls)
TYPED = {
    "shd2-coverage@csm": ("SHD-2", "coverage-csm", ["caster-opaque"]),
    "shd2-coverage@csm-apple9": (None, "coverage-csm-apple9", ["caster-opaque"]),
    "coverage-csm-async": (None, "coverage-csm-async", ["caster-opaque"]),
    "coverage-csm-transients": (None, "coverage-csm-transients", ["caster-opaque"]),
    "blend-ghost@csm": (None, "ghost-csm", ["caster-opaque"]),
}


def own_keys(registry):
    return {name: spec for name, spec in registry.keys.items() if spec["module"] == "18b"}


class KeyModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = f16_check.load_registry()

    def test_k1_the_module_lists_exactly_the_five_keys(self):
        self.assertIn("18b", self.registry.modules)
        keys = own_keys(self.registry)
        self.assertEqual(sorted(keys), sorted(TYPED))
        self.assertEqual(len(keys), 5)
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

    def test_k2_the_gate_key_names_its_control(self):
        self.assertEqual(self.registry.keys["shd2-coverage@csm"]["controls"], ["caster-opaque"])
        self.assertEqual(self.registry.keys["shd2-coverage@csm"]["threshold"], "shd2")

    def test_k4_the_plan_mode_names_the_keys(self):
        for name, line in (("shd2-coverage@csm", "# shd2-coverage@csm: gate SHD-2"),
                           ("blend-ghost@csm", "# blend-ghost@csm: gate None")):
            out, err = io.StringIO(), io.StringIO()
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", name])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn(line, out.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main(verbosity=2)
