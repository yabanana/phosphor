#!/bin/zsh
# F16 ticket 22 (brief 22b): the backend of the activation keys of tools/f16_keys/22.py, started by tools/f16_check.py (kind `script`) inside
# the GPU lock it holds.  Usage: f16_activation_gate.sh BINARY OUTDIR RIG [--control NAME]
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock
# of its own (stdlib Python: tools/f16_activation_gate.py).
exec python3 -I "${0:A:h}/f16_activation_gate.py" "$@"
