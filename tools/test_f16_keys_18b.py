#!/usr/bin/env python3
"""F16 ticket 18b (brief 18b1): tests of the key module tools/f16_keys/18b.py (the SHD-2 keys and the acceptance keys of the CSM rules of
blended casters).

K1 the module loads through the real registry and lists exactly the six typed keys, each a `script` key of the wrapper whose rig and
controls the backend's table (tools/f16_blend_ray.py) defines; K2 the 04 placeholder `pending:SHD-2:18b` is retired and the gate SHD-2 is
active; K3 (control) without the module the placeholder stays pending; K4 the plan mode of tools/f16_check.py names the keys active.

Run offline (also `ctest -R f16_keys_18b_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_18b.py
"""
from __future__ import annotations

import contextlib
import io
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import f16_check  # noqa: E402
import f16_blend_ray as blend  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
# typed from the brief (item 4): key -> (gate, rig, controls)
TYPED = {
    "shd2-coverage@csm": ("SHD-2", "coverage-csm", ["caster-opaque"]),
    "shd2-coverage@csm-cache": ("SHD-2", "coverage-csm-cache", ["caster-opaque"]),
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

    def test_k1_the_module_lists_exactly_the_six_keys(self):
        self.assertIn("18b", self.registry.modules)
        keys = {name: spec for name, spec in own_keys(self.registry).items() if not name.startswith("pending:")}
        self.assertEqual(sorted(keys), sorted(TYPED))
        self.assertEqual(len(keys), 6)
        for name, (gate, rig, controls) in TYPED.items():
            with self.subTest(key=name):
                spec = keys[name]
                self.assertEqual((spec["owner"], spec["kind"], spec["script"], spec["scene"]), ("18b", "script", "tools/f16_blend_ray_check.sh", None))
                self.assertEqual((spec["gate"], spec["rig"], spec["controls"]), (gate, rig, controls))
                self.assertTrue(spec["gated"])
                self.assertIn(name, self.registry.activated)
                self.assertIn(rig, blend.RIGS)
                self.assertEqual(sorted(blend.RIGS[rig]["controls"]), sorted(spec["controls"]))
                self.assertTrue(blend.plan(rig, None)["arms"])
                for control in spec["controls"]:
                    self.assertTrue(blend.plan(rig, control)["arms"], control)
                self.assertTrue((REPO / spec["script"]).is_file())

    def test_k2_the_placeholder_is_retired_and_the_gate_is_active(self):
        placeholder = "pending:SHD-2:18b"
        self.assertIn(placeholder, self.registry.retired)
        self.assertEqual(f16_check.key_state(self.registry, placeholder), "retired")
        self.assertEqual(self.registry.keys[placeholder]["controls"], ["caster-opaque"])
        self.assertTrue(f16_check.gate_table(self.registry)["SHD-2"]["active"])
        for name in ("shd2-coverage@csm", "shd2-coverage@csm-cache"):
            self.assertEqual(self.registry.keys[name]["controls"], ["caster-opaque"])
            self.assertEqual(self.registry.keys[name]["threshold"], "shd2")

    def test_k3_without_the_module_the_placeholder_stays_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp) / "keys"
            folder.mkdir()
            for path in sorted(KEYS_DIR.glob("*.py")):
                if path.name != "18b.py":
                    shutil.copy(path, folder / path.name)
            without = f16_check.load_registry(folder)
        self.assertEqual(f16_check.key_state(without, "pending:SHD-2:18b"), "pending")
        self.assertFalse(f16_check.gate_table(without)["SHD-2"]["active"])
        self.assertNotIn("shd2-coverage@csm", without.keys)

    def test_k4_the_plan_mode_names_the_keys_active(self):
        for name, line in (("shd2-coverage@csm", "# shd2-coverage@csm: active (ticket 18b, gate SHD-2)"),
                           ("blend-ghost@csm", "# blend-ghost@csm: active (ticket 18b, gate None)")):
            out, err = io.StringIO(), io.StringIO()
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", name])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn(line, out.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main(verbosity=2)
