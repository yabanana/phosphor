#!/usr/bin/env python3
"""F16 ticket 18a (brief 18a1): tests of the key module tools/f16_keys/18a.py (the SHD-1 / SHD-3 keys and the acceptance keys).

K1 the module loads through the real registry and lists exactly the thirteen typed keys, each a `script` key of the wrapper whose rig and
controls the backend's table (tools/f16_blend_ray.py) defines; K2 the two 04 placeholders are retired and the gates SHD-1 / SHD-3 are
active; K3 (control) without the module both placeholders stay pending; K4 the plan mode of tools/f16_check.py names the keys active.

Run offline (also `ctest -R f16_keys_18a_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_18a.py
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
        keys = {name: spec for name, spec in own_keys(self.registry).items() if not name.startswith("pending:")}
        self.assertEqual(sorted(keys), sorted(TYPED))
        self.assertEqual(len(keys), 13)
        for name, (gate, rig, controls) in TYPED.items():
            with self.subTest(key=name):
                spec = keys[name]
                self.assertEqual((spec["owner"], spec["kind"], spec["script"], spec["scene"]), ("18a", "script", "tools/f16_blend_ray_check.sh", None))
                self.assertEqual((spec["gate"], spec["rig"], spec["controls"]), (gate, rig, controls))
                self.assertTrue(spec["gated"])
                self.assertIn(name, self.registry.activated)
                self.assertIn(rig, blend.RIGS)
                self.assertEqual(sorted(blend.RIGS[rig]["controls"]), sorted(spec["controls"]))
                self.assertTrue(blend.plan(rig, None)["arms"])
                for control in spec["controls"]:
                    self.assertTrue(blend.plan(rig, control)["arms"], control)
                self.assertTrue((REPO / spec["script"]).is_file())

    def test_k2_the_placeholders_are_retired_and_the_gates_are_active(self):
        for placeholder, gate, controls in (("pending:SHD-1:18a", "SHD-1", ["caster-opaque"]), ("pending:SHD-3:18a", "SHD-3", ["tlas-opaque"])):
            self.assertIn(placeholder, self.registry.retired)
            self.assertEqual(f16_check.key_state(self.registry, placeholder), "retired")
            self.assertEqual(self.registry.keys[placeholder]["controls"], controls)
            self.assertTrue(f16_check.gate_table(self.registry)[gate]["active"], gate)
        self.assertEqual(self.registry.keys["shd1-coverage@rt"]["controls"], ["caster-opaque"])
        for name in ("shd3-ghost@A", "shd3-ghost@B", "shd3-ghost@C"):
            self.assertEqual(self.registry.keys[name]["controls"], ["tlas-opaque"])

    def test_k3_without_the_module_both_placeholders_stay_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp) / "keys"
            folder.mkdir()
            for path in sorted(KEYS_DIR.glob("*.py")):
                if path.name != "18a.py":
                    shutil.copy(path, folder / path.name)
            without = f16_check.load_registry(folder)
        for placeholder in ("pending:SHD-1:18a", "pending:SHD-3:18a"):
            self.assertEqual(f16_check.key_state(without, placeholder), "pending")
        self.assertFalse(f16_check.gate_table(without)["SHD-1"]["active"])
        self.assertFalse(f16_check.gate_table(without)["SHD-3"]["active"])
        self.assertNotIn("shd1-coverage@rt", without.keys)

    def test_k4_the_plan_mode_names_the_keys_active(self):
        for name, line in (("shd1-coverage@rt", "# shd1-coverage@rt: active (ticket 18a, gate SHD-1)"),
                           ("shd1-coverage@rt-apple9", "# shd1-coverage@rt-apple9: active (ticket 18a, gate None)")):
            out, err = io.StringIO(), io.StringIO()
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = f16_check.main(["--out", str(pathlib.Path(tmp) / "plan"), "--only", name])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn(line, out.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main(verbosity=2)
