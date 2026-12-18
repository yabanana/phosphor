#!/bin/zsh
# F16 01a: the five F15 exactness captures (F13 lighting paths) of a build, API validation only (no shader validation:
# F14.4 instrumentation defect), fixed timestep, linear PFM + PNG, and a report JSON per case (the F15 script wrote none).
# The report is written after the frame: the PFM and PNG outputs do not depend on it.
#
# usage: f16_exact.sh BUILD_DIR OUTDIR [--sponza FILE]
#   BUILD_DIR holds the `phosphor` binary.  --sponza defaults to <main checkout>/assets/sponza/Sponza.gltf (the first entry
#   of `git worktree list --porcelain`; worktrees have no assets/sponza).
#   EXTRA (environment, word-split) is appended to every case.
# Starts GPU processes: run it under `python3 tools/gpu_lock.py zsh tools/f16_exact.sh ...`.
# Exit: 0 all cases ok, 1 a case failed, 2 usage, 3 another phosphor is running.
set -e
SELF=${0:A}
ROOT=${SELF:h:h}
SPONZA=""
POS=()
while (( $# )); do
  case $1 in
    --sponza) SPONZA=$2; shift 2 ;;
    *) POS+=($1); shift ;;
  esac
done
(( ${#POS} == 2 )) || { echo "usage: f16_exact.sh BUILD_DIR OUTDIR [--sponza FILE]" >&2; exit 2; }
B=${POS[1]}; O=${POS[2]}
if [[ -z $SPONZA ]]; then
  MAIN=$(git -C $ROOT worktree list --porcelain | sed -n '1s/^worktree //p')
  SPONZA=$MAIN/assets/sponza/Sponza.gltf
fi
[[ -x $B/phosphor ]] || { echo "no executable $B/phosphor" >&2; exit 2; }
[[ -f $SPONZA ]] || { echo "no scene file $SPONZA" >&2; exit 2; }
mkdir -p $O
APP=$B/phosphor
COMMON=(--fixed-timestep --offscreen --no-ui --no-vsync --no-gpu-timing --render-path visibility)
typeset -A CASE
CASE[sponza-d2]="--scene $SPONZA --bench 4 --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --resolution 1280x720 --day-length 64 --warmup 48 --frames 1"
CASE[cornell-restir]="--bench 6 --rt on --shadows rt --lighting restir --gi ddgi --reflections rt --ao rtao --lighting-denoise custom --resolution 960x540 --warmup 48 --frames 1"
CASE[cornell-clustered-ssr]="--bench 6 --rt on --lighting clustered --gi cache --reflections ssr --ao gtao --resolution 960x540 --warmup 48 --frames 1"
CASE[manylights-restir]="--bench 5 --rt on --lighting restir --reflections probes --resolution 960x540 --warmup 48 --frames 1"
CASE[grid-sky]="--bench 2 --atmosphere on --fog on --clouds on --start-hour 15.5 --resolution 960x540 --warmup 48 --frames 1"
failed=0
for k in ${(ok)CASE}; do
  pgrep -x phosphor >/dev/null && { echo "another phosphor running"; exit 3; }
  rc=0
  env -u MTL_SHADER_VALIDATION MTL_DEBUG_LAYER=1 $APP ${=CASE[$k]} $COMMON ${=EXTRA:-} --report $O/$k.json --capture $O/$k.png --capture-linear $O/$k.pfm > $O/$k.log 2>&1 || rc=$?
  if (( rc != 0 )); then
    echo "$k FAILED (exit $rc)"; tail -3 $O/$k.log; failed=1; continue
  fi
  echo "$k ok $(grep -c -iE 'validation|error' $O/$k.log || true) validation-or-error lines; $(tail -1 $O/$k.log)"
done
exit $failed
