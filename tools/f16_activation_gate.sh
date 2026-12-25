#!/bin/zsh
# The name by which the recorded F16 battery steps start f16_activation_gate.py.  Usage: BINARY OUTDIR RIG [--control NAME]
exec python3 -I "${0:A:h}/f16_activation_gate.py" "$@"
