#!/bin/zsh
# F16 ticket 18a (brief 18a1): the backend of the `script` keys of tools/f16_keys/18a.py (SHD-1 / SHD-3 and the acceptance keys), started by
# tools/f16_check.py (kind `script`) inside the GPU lock it holds.  Usage: f16_blend_ray_check.sh BINARY OUTDIR RIG [--control NAME]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock of
# its own; mitsuba + numpy come from the offline uv cache (the reference renders of tools/f15_shadow_reference.py, item 5 of the brief).
exec uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I "${0:A:h}/f16_blend_ray.py" "$@"
