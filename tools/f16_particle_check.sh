#!/bin/zsh
# F16 ticket 31b (runner side, brief 31c): the backend of the particle pool keys of tools/f16_keys/31b.py.
# usage: f16_particle_check.sh BINARY OUTDIR RIG [--control order|seed|drop]
# The runner (tools/f16_check.py, kind `script`) starts it with `zsh` while it holds the GPU lock; exit 0 gate met, 1 gate failed,
# 2 usage, 3 invalid run.
exec python3 -I "${0:A:h}/f16_particle_check.py" "$@"
