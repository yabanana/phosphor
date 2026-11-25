#!/bin/zsh
# F16 ticket 38a: the backend of the guide-capture keys of tools/f16_keys/38a.py, started by tools/f16_check.py (kind `script`) inside the
# GPU lock it holds.  Usage: f16_guide_capture_check.sh BINARY OUTDIR RIG [--control pre-pack]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer runs one at a time, no lock of its own.
exec python3 -I "${0:A:h}/f16_guide_capture_check.py" "$@"
