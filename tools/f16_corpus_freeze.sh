#!/bin/zsh
# F16 01a: the complete F13/F14 corpus on a build: the frozen plan with the d4-fallback ROI configuration, the 18 frozen
# reference clips (same cases, references and ROI as the F13/F14 closure final4 run), the run with a retry while the GPU lock
# is busy (exit 4 of tools/f13_f14_check.py).
#
# usage: f16_corpus_freeze.sh BINARY OUTDIR [--clips DIR]
#   BINARY: the phosphor executable; its metallib is BINARY's folder/shaders/phosphor.metallib.
#   OUTDIR must not exist (exit 2 otherwise).  --clips defaults to <main checkout>/build/f13-reference-clips-20261110 (the first
#   entry of `git worktree list --porcelain`).
#   Under the heavy lock (F16_HEAVY_LOCK_WEIGHT=2) the checker takes a private lock file inside OUTDIR: the heavy lock already
#   holds the shared GPU lock file and a second flock on it would never succeed.
# Starts GPU processes: run it under `python3 tools/gpu_lock.py zsh tools/f16_corpus_freeze.sh ...`.
# Exit: the corpus run's exit code (0 green), 2 usage.
set -e
ROOT=${0:A:h:h}
CLIPS=""
POS=()
while (( $# )); do
  case $1 in
    --clips) CLIPS=${2:A}; shift 2 ;;
    *) POS+=($1); shift ;;
  esac
done
(( ${#POS} == 2 )) || { echo "usage: f16_corpus_freeze.sh BINARY OUTDIR [--clips DIR]" >&2; exit 2; }
B=${POS[1]:A}; P=${POS[2]:A}
if [[ -z $CLIPS ]]; then
  MAIN=$(git -C $ROOT worktree list --porcelain | sed -n '1s/^worktree //p')
  CLIPS=$MAIN/build/f13-reference-clips-20261110
fi
[[ -x $B ]] || { echo "no executable $B" >&2; exit 2; }
[[ -d $CLIPS ]] || { echo "no clips folder $CLIPS" >&2; exit 2; }
[[ -e $P ]] && { echo "output exists" >&2; exit 2; }
METALLIB=${B:h}/shaders/phosphor.metallib
O=$CLIPS
cd $ROOT
GPULOCK=()
[[ ${F16_HEAVY_LOCK_WEIGHT:-} == 2 ]] && GPULOCK=(--gpu-lock $P/gpu.lock)
python3 tools/f13_f14_check.py --binary $B --metallib $METALLIB --out $P --roi-config $O/roi-config-d4-fallback.json | tail -1
ARGS=()
for S in mirror roughness moving-light disocclusion; do for V in raw custom rt8-control; do ARGS+=(--case $S-$V=$O/$S-k8/clip-k8); done; done
ARGS+=(--case metalfx-fallback=$O/roughness-k8/clip-k8)
for V in raw custom rt8-control ssr-custom; do ARGS+=(--case rough-emitter-$V=$O/rough-emitter/clip); done
for C in probe-box-t0 negative-f13-probe-parallax probe-box-rt-capture; do ARGS+=(--case $C=$O/probe-box/clip); done
for C in ao-cavity-gtao ao-cavity-rtao; do ARGS+=(--case $C=$O/ao-cavity/clip); done
python3 tools/f13_reference_clip.py refs $P/frozen-manifest.json $ARGS --out $P/refs.json
git -C $ROOT rev-parse HEAD > $P/head.txt; git -C $ROOT diff > $P/worktree.diff
shasum -a 256 $B $METALLIB > $P/binary.sha256
cp $O/roi-config-d4-fallback.json $P/
set +e
while true; do
  python3 tools/f13_f14_check.py --binary $B --metallib $METALLIB --run --manifest $P/frozen-manifest.json --out $P --references $P/refs.json $GPULOCK > $P.log 2>&1
  rc=$?
  [[ $rc -eq 4 ]] && { sleep 60; continue; }
  break
done
echo "corpus exit $rc" >> $P.log
find $P -name "*.pfm" -delete
tail -4 $P.log
exit $rc
