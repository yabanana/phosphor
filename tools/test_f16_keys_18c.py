#!/usr/bin/env python3
"""F16 closure round (attempt 7), decision D12: tests of the key module tools/f16_keys/18c.py (`blend-ghost@csm-fog`, the CSM froxel source with a
ghost pane).

K1 the module loads through the real registry and lists exactly the one typed key, a `script` key of the wrapper whose rig and control the backend's
table (tools/f16_blend_ray.py) defines; K2 the plan mode of tools/f16_check.py names the key active and lists no capture line (a script key);
K3 the key is distinct from `blend-ghost@csm` (F14 off, the room rig): its rig, scenes and F14 flags differ.

Run offline (also `ctest -R f16_keys_18c_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_18c.py
"""
from __future__ import annotations

import contextlib
import io
import json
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

KEY = "blend-ghost@csm-fog"
ROOM = "blend-ghost@csm"


class KeyModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = f16_check.load_registry()

    def test_k1_the_module_lists_exactly_the_typed_key(self):
        own = {name: spec for name, spec in self.registry.keys.items() if spec["module"] == "18c"}
        self.assertEqual(sorted(own), [KEY])
        spec = own[KEY]
        self.assertEqual((spec["owner"], spec["kind"], spec["script"], spec["scene"], spec["gate"], spec["threshold"]),
                         ("18c", "script", "tools/f16_blend_ray_check.sh", None, None, None))
        self.assertEqual((spec["rig"], spec["controls"], spec["gated"]), ("ghost-csm-fog", ["caster-opaque"], True))
        self.assertIn(KEY, self.registry.activated)
        self.assertEqual(f16_check.key_state(self.registry, KEY), "active")
        self.assertEqual(f16_check.script_rig(KEY, spec), "ghost-csm-fog")
        self.assertIn(spec["rig"], blend.RIGS)
        self.assertEqual(sorted(blend.RIGS[spec["rig"]]["controls"]), spec["controls"])
        self.assertTrue((REPO / spec["script"]).is_file())
        self.assertEqual(f16_check._numbers(spec), [])

    def test_k2_the_plan_names_the_key_active(self):
        out = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-18c-")).resolve()
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = f16_check.main(["--out", str(out), "--binary", "/b/phosphor", "--only", KEY])
            except SystemExit as exit_:
                code = exit_.code
        self.assertEqual(code, 0)
        self.assertIn(f"# {KEY}: active (ticket 18c, gate None)", stdout.getvalue().splitlines())
        plan = json.loads((out / "plan.json").read_text())["plan"]
        self.assertNotIn("capture", plan[KEY])

    def test_k3_the_rig_differs_from_the_room_rig_by_scenes_and_f14(self):
        room, fog = blend.plan("ghost-csm", None)["arms"], blend.plan("ghost-csm-fog", None)["arms"]
        self.assertEqual([arm.name for arm in room], [arm.name for arm in fog])
        self.assertEqual([arm.scene for arm in room], ["blend-ghost", "blend-ghost-none"])
        self.assertEqual([arm.scene for arm in fog], ["blend-ghost-open", "blend-ghost-open-none"])
        room_text, fog_text = " ".join(blend.GHOST_CSM.split()), " ".join(blend.GHOST_CSM_FOG.split())
        self.assertIn("--atmosphere off --fog off --clouds off", room_text)
        self.assertIn("--atmosphere on --atmo-freeze-clock --fog on --clouds off", fog_text)
        self.assertEqual(room_text.split("--atmosphere")[0], fog_text.split("--atmosphere")[0])  # the CSM set before the F14 flags is the same
        self.assertEqual(self.registry.keys[ROOM]["controls"], self.registry.keys[KEY]["controls"])


if __name__ == "__main__":
    unittest.main()
