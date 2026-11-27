#!/bin/zsh
# F16 ticket 41 (brief 41b): the backend of the `script` keys of tools/f16_keys/41.py (attached decals, decal order: DEC-8, DEC-9 and the
# DEC-2 / DEC-3 rows of ticket 41), started by tools/f16_check.py (kind `script`) inside the GPU lock it holds.
# Usage: f16_decal_attach_check.sh BINARY OUTDIR RIG [--control NAME]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock of its
# own; numpy comes from the offline uv cache (the reference and the judges are numpy).
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_decal_attach.py" "$@"
