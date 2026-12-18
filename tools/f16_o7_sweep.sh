#!/bin/zsh
# F16 closure (rule O7): the allocation sweep of tools/f16_o7_sweep.py (the decal rigs and clips, per frame).  Usage: see that file.
# numpy (imported by f16_decal_check) comes from the offline uv cache, as for tools/f16_decal_check.sh.
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_o7_sweep.py" "$@"
