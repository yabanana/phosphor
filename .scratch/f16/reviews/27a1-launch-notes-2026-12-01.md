# 27a1 launch corrections (found by the 26b review, 2026-12-01)

The fixed `--volume-oracle` directory of key 10 serves one run only (`src/platform/metal/volume_diagnostics.cpp:142-143` throws when the frame file exists; an oracle FAIL makes the engine exit 1, `src/app/engine.cpp:2332-2333`). At launch:
- delete `FOG_ORACLE = "build/f16-volume-oracle/ras-volume-slab-fog"` (27a1.md:169);
- key 10 (`:189-191`) becomes `"ras-volume-slab@fog": {"gate": None, "kind": "ras-fog-report", "owner": "27", "threshold": None, "controls": [], "scene": "ras-volume-slab", "gated": False, "needs": ["ras-volume-slab@model"], "extra": ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1"], "folder_extra": ["--volume-oracle", "oracle"]}`;
- plan check (`:301`): ` --volume-oracle <plan out>/ras-volume-slab@fog/oracle --capture-linear `;
- RB6 (`:352`): 17b's per-capture `folder_extra` instead of a fixed directory; oracle-PASS / exit-1 note;
- step 0 (`:473`): require 17b merged (`rg -n '"folder_extra"' __SLOT__/tools/f16_check.py`), stop without it.
Also: `17.md:1405`, `:1524` and `19b.md:37` mention 26b's fog key / +1 — stale since 26b's review (the key is added by an activation commit after 17 and 17b); fix at their launch re-typing.
