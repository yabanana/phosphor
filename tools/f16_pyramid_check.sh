#!/bin/zsh
# F16 ticket 23: the backend of the PYR-1 keys of tools/f16_keys/23.py, started by tools/f16_check.py (kind `script`) inside the GPU lock it
# holds.  Usage: f16_pyramid_check.sh BINARY OUTDIR RIG [--control box]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock
# of its own; the numpy evaluator runs in its own CPU-only uv process (tools/f16_pyramid_compare.py).
exec python3 -I "${0:A:h}/f16_pyramid_check.py" "$@"
