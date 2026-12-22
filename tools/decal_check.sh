#!/bin/zsh
# The wrapper of tools/decal_check.py for the `script` keys of the decal cases, started by tools/f16_check.py inside the GPU lock it holds.
# Usage: decal_check.sh BINARY OUTDIR CASE [--control NAME]
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/decal_check.py" "$@"
