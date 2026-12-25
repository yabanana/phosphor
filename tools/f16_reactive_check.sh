#!/bin/zsh
# The name by which the recorded F16 battery steps start f16_reactive_check.py.  Usage: BINARY OUTDIR RIG [--control NAME]
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_reactive_check.py" "$@"
