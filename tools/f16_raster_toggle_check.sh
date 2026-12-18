#!/bin/zsh
# F16 ticket 27b (brief 27b1): the backend of the script keys ras-volume-toggle@activation / @deferral of tools/f16_keys/27b.py, started by
# tools/f16_check.py (kind `script`) inside the GPU lock it holds.  Usage: f16_raster_toggle_check.sh BINARY OUTDIR RIG [--control NAME]
# Rigs: activation (control no-toggle), deferral (control pipeline-sync).  Exit 0 gate met, 1 gate failed, 2 usage, 3 invalid run;
# OUTDIR/summary.json for 0, 1 and 3.  Renderer processes one after the other, no lock of its own (stdlib Python:
# tools/f16_raster_toggle_check.py, which reuses tools/f16_activation_gate.py).
exec python3 -I "${0:A:h}/f16_raster_toggle_check.py" "$@"
