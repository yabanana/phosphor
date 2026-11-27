#!/bin/zsh
# F16 ticket 24 (brief 24b1): the backend of the route keys of tools/f16_keys/24.py, started by tools/f16_check.py (kind `script`) inside
# the GPU lock it holds.  Usage: f16_route_check.sh BINARY OUTDIR RIG [--control route-off]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  At most two renderer processes per call.
exec python3 -I "${0:A:h}/f16_route_check.py" "$@"
