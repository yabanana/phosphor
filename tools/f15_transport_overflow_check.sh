#!/bin/zsh
# The name by which the recorded F16 battery steps start this case of overflow_check.py.  Usage: BINARY OUTDIR [SCENARIO]
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/overflow_check.py" "${0:t:r}" "$@"
