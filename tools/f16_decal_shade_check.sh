#!/bin/zsh
# F16 ticket 40 (brief 40b): the backend of the `script` keys of tools/f16_keys/40.py (decal normals, DEC-4 / DEC-7 and their acceptance keys),
# started by tools/f16_check.py (kind `script`) inside the GPU lock it holds.  Usage: f16_decal_shade_check.sh BINARY OUTDIR RIG [--control NAME]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock of its
# own; numpy comes from the offline uv cache (the reference and the judges are numpy).
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_decal_shade.py" "$@"
