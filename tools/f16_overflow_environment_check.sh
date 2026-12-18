#!/bin/zsh
# F16 ticket 44c (inherited defect D07), GPU fixture (macOS): a lit frame drawn through the indexed overflow fallback must
# match the same frame drawn by the meshlet/visibility path.  The lit overflow fragment (forward_surface_lit_fs) used to pass a
# zero declared environment and a zero sun angular radius to shadeSurface where the visibility resolve passes the declared
# values, so overflow pixels of a scene with an environment lost ambient terms.  Method of tools/f15_subsurface_overflow_check.sh
# (normal run, forced-overflow run with --debug-meshlets 1 --debug-meshlets-corrupt count whose self-check fails by design with
# exit 1, mean |overflow - normal| over the frame and over the covered pixels, limit 2e-3) plus --pipeline-sync and a check that
# both runs report fallbackDraws == 0 (the M of the log line "PIPELINES ... fallbacks N (draws M)").
# The metallib is the one next to BINARY (the app resolves shaders/phosphor.metallib beside its executable).
# Usage: tools/f16_overflow_environment_check.sh BINARY OUTDIR [SCENARIO]   (default SCENARIO roughness-extremes)
#   EXTRA_ARGS (word-split) is appended to both runs.
# Exit: 0 PASS, 1 FAIL (mean > 2e-3 or draws != 0), 2 usage / missing binary / another phosphor running, 4 crash.
# The last line is "f16_overflow_environment_check: PASS|FAIL frame_mean=<x> covered_mean=<y> draws=<n>,<n>".
T=f16_overflow_environment_check
(( $# >= 2 && $# <= 3 )) || { echo "usage: $0 BINARY OUTDIR [SCENARIO]"; exit 2; }
B=${1:A}; P=$2; S=${3:-roughness-extremes}
[[ -x $B && -n $P ]] || { echo "usage: $0 BINARY OUTDIR [SCENARIO] (missing binary $B)"; exit 2; }
mkdir -p $P || { echo "$T: cannot create output folder $P"; exit 2; }
P=${P:A}
BASE=(--scene procedural --bench 2 --material-scenario $S --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --reflection-samples 8 --lighting-seed 1 --post --upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --debug-lighting 1 --capture-linear-signal hdr --capture-linear-frame 63 --pipeline-sync)
XA=(${=EXTRA_ARGS})
typeset -A DRAWS
for V in normal overflow; do
  pgrep -x phosphor >/dev/null && { echo "$T: another phosphor process is running"; exit 2; }
  OVF=(); [[ $V == overflow ]] && OVF=(--debug-meshlets 1 --debug-meshlets-corrupt count)
  rm -f $P/$V.pfm $P/$V.log
  $B $BASE $OVF $XA --capture-linear $P/$V.pfm > $P/$V.log 2>&1; code=$?
  # Normal: exit 0.  Overflow: the meshlet self-check fails by design (exit 1); anything else is a crash.
  if [[ $V == normal ]]; then (( code == 0 )) || { echo "$T: CRASH $V exit $code"; exit 4; }
  else (( code <= 1 )) || { echo "$T: CRASH $V exit $code"; exit 4; }; fi
  DRAWS[$V]=$(sed -nE 's/.*fallbacks [0-9]+ \(draws ([0-9]+)\).*/\1/p' $P/$V.log | tail -1)
  [[ -n ${DRAWS[$V]} && -s $P/$V.pfm ]] || { echo "$T: CRASH $V exit $code"; exit 4; }
done
R=$(uv run --offline --no-project --python 3.13 --with numpy python -I - $P <<'PY'
import sys
import numpy as np
def rd(p):
    b = open(p, 'rb').read(); parts = b.split(b'\n', 3); w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3][:w * h * 12], dtype='<f4').reshape(h, w, 3)
d = sys.argv[1]; a = rd(d + '/normal.pfm'); b = rd(d + '/overflow.pfm')
diff = np.abs(a - b)
covered = (np.maximum(a, b).max(axis=2) > 0.01)
frame = float(diff.mean())
obj = float(diff[covered].mean()) if covered.any() else 0.0
print('%.6f %.6f %d' % (frame, obj, 1 if max(frame, obj) <= 2e-3 else 0))
PY
)
(( $? == 0 )) && [[ $R =~ '^[0-9.]+ [0-9.]+ [01]$' ]] || { echo "$T: CRASH compare exit 1"; exit 4; }
R=(${=R})
VERDICT=PASS; CODE=0
if [[ $R[3] != 1 || ${DRAWS[normal]} != 0 || ${DRAWS[overflow]} != 0 ]]; then VERDICT=FAIL; CODE=1; fi
echo "$T: $VERDICT frame_mean=$R[1] covered_mean=$R[2] draws=${DRAWS[normal]},${DRAWS[overflow]}"
exit $CODE
