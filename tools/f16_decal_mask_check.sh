#!/bin/zsh
# F16 ticket 37 / brief 37b: the backend of the decal tile mask keys of tools/f16_keys/37b.py, started by tools/f16_check.py (kind
# `script`) inside the GPU lock it holds.  Usage: f16_decal_mask_check.sh BINARY OUTDIR RIG [--control mask]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  One renderer process, no lock of its own.
exec python3 -I "${0:A:h}/f16_decal_mask_check.py" "$@"
