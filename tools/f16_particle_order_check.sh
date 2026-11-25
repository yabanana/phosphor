#!/bin/zsh
# F16 ticket 32b: the backend of the particle-ordering keys of tools/f16_keys/32.py, started by tools/f16_check.py (kind `script`) inside
# the GPU lock it holds.  Usage: f16_particle_order_check.sh BINARY OUTDIR RIG
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  One renderer process per rig (two for rt
# and overflow), no lock of its own.
exec python3 -I "${0:A:h}/f16_particle_order_check.py" "$@"
