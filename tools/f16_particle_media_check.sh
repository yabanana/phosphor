#!/bin/zsh
# F16 ticket 35b (brief 35b1): the backend of the PAR-6 / PAR-7 keys and of the path matrix of tools/f16_keys/35b.py, started by tools/f16_check.py
# (kind `script`) inside the GPU lock it holds.  Usage: f16_particle_media_check.sh BINARY OUTDIR RIG [--control NAME]   (RIG: fog | fog-apple9 |
# fog-rt-off | fog-additive | soft | soft-overflow | soft-apple9 | soft-temporal | soft-late | soft-late-async | soft-async | soft-transients |
# soft-transparency-off | lit-reseed; NAME: fog-at-opaque-depth for fog, soft-fade-off for soft)
# Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run; OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock of
# its own; a control invocation starts none; numpy comes from the offline uv cache (the reference and the judges are numpy).
exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/f16_particle_media_check.py" "$@"
