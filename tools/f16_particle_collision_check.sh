#!/bin/zsh
# F16 ticket 34 (brief 34b): the backend of the particle collision keys (tools/f16_keys/34.py), started by tools/f16_check.py.
# usage: f16_particle_collision_check.sh BINARY OUTDIR RIG [--control restitution-1|onscreen]
# exit: 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.
exec python3 -I "${0:A:h}/f16_particle_collision_check.py" "$@"
