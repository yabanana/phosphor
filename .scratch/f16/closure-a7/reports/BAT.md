# WP BAT report (closure round, attempt 7) -- IN PROGRESS

Contract committed first: `.scratch/f16/closure-a7/patch-run-schema.md` (fragment conventions, ids, `patch-run` fields, the
`46c` closure brief and `tools/f16_closure_merge.py`).  Short form of a patch-run entry:

    {"id": "CTRL.<label>", "class": "step", "row": N, "type": "patch-run", "anchor": "...", "why": "...",
     "patch": "tools/f16_battery/patches/<id>.patch", "patch_sha256": "<64 hex>", "base": "root" | "<marker>",
     "run": {<a command or f16-run spec; {ROOT} {B} {BIN} = patch tree, {BASE_ROOT} {BASE_BIN} = unpatched>},
     "expect": "red" | "green", "red_exit": [..] (optional), "red_regex": [..] (optional)}

The rest of this report follows when the WP is done.
