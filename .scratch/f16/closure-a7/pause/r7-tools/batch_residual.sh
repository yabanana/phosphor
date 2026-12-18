#!/bin/zsh
# R7 residual review: re-verification inside ONE tools/gpu_lock.py hold (the caller).
#   1. the 21 hold rigs and the thirteen committed rigs; 2. identity new vs the phase/f16 HEAD build (b5b1e31b) for row 7, arm-b (extra) and the f16_check
#   transparency subset (f16cmds): cmp_trees, fallback draws / archive misses; 3. O7 (flip o7 + control) and the hold kinds' O7 (edit in
#   the warm-up: gpu_allocations of the measured frames).  Captures deleted after their verdicts.  Stops (exit 3) below 25 GB free.
set -u
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor/1597acae-cc91-42e7-b254-a2edb4a749ce/scratchpad
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acb8f80866a1d8b32
HEADBIN=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/release/phosphor
V=$S/verdict-residual.txt
M=$S/misskeys-residual.txt
R=$W/build/r7-residual
cd $W
disk() {
  local free=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
  echo "disk free ${free} GB before $1" | tee -a $V
  if (( free < 25 )); then echo "STOP: disk below 25 GB before $1" | tee -a $V; exit 3; fi
}
shas() { echo "binaries ($1): new $(shasum -a 256 $W/build/release/phosphor | cut -c1-16) head $(shasum -a 256 $HEADBIN | cut -c1-16)" | tee -a $V; }
pair() { # NAME OUTDIR-STEM: new, head, cmp
  local n=$1 o=$2
  rm -rf $S/$o-new $S/$o-head $S/logs-$n-new-res $S/logs-$n-head-res
  disk "$n new";  python3 -I $S/run_cmds.py $S/$n-new.json $S/logs-$n-new-res | tail -1 | sed "s/^/$n new: /" | tee -a $V
  disk "$n head"; python3 -I $S/run_cmds.py $S/$n-head.json $S/logs-$n-head-res | tail -1 | sed "s/^/$n head: /" | tee -a $V
  echo "$n new vs head: $(python3 -I $S/cmp_trees.py $S/$o-head $S/$o-new | tail -1)" | tee -a $V
  python3 -I $S/cmp_trees.py $S/$o-head $S/$o-new | rg -v " 0 px| identical" | head -20 >> $V
  python3 -I $S/pipe_cmp.py $S/logs-$n-head-res $S/logs-$n-new-res | tail -3 | sed "s/^/$n (head -> new) /" | tee -a $V
  python3 -I $S/miss_keys.py "$n(head->new)" $S/logs-$n-head-res $S/logs-$n-new-res >> $M
  rm -rf $S/$o-head $S/$o-new
}
echo "R7 residual review on 5eb1d0b9+, $(date '+%F %T')" | tee -a $V
shas start
echo "per-key archive misses (residual), $(date '+%F %T')" > $M
rm -rf $R; mkdir -p $R
HOLD=(); for k in trans liquid thick spawn own move rebuild; do HOLD+=(hold-$k hold-$k-d3 hold-$k-control); done
for rig in $HOLD solo-vo solo-vn solo-ao solo-vc blend-only blend-only-d3 blend-only-control late-lit late-lit-d3 late-lit-control late-identity late-identity-d3 late-control; do
  disk $rig
  t0=$(date +%s)
  zsh $W/.scratch/f16/closure-a7/r7-rigs.sh $W/build/release/phosphor $R/$rig $rig > $R/$rig.out 2>&1
  rc=$?
  echo "== $rig: rc $rc, $(( $(date +%s) - t0 )) s" | tee -a $V
  cat $R/$rig.out | tee -a $V
  find $R/$rig -name '*.pfm' -delete
done
echo "RIGS DONE $(date '+%T')" | tee -a $V
pair row7 row7
pair extra extra
pair f16cmds f16p
rg "^MISSKEYS" $M | tee -a $V
echo "IDENTITY DONE $(date '+%T')" | tee -a $V
zsh $S/flip_runs.sh o7 control > $S/flip-residual.log 2>&1
rg "^===|rc=|gpu_allocations|OK:|FAIL:|allocations tool" $S/flip-residual.log | tee -a $V
COMMON=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
        --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
        --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto)
for k in trans liquid thick spawn own move rebuild; do
  log=$R/o7-hold-$k.log
  env PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 $W/build/release/phosphor $COMMON --material-scenario route-toggle/hold=$k --material-toggle-every 30 \
      --frames 240 --warmup 120 --offscreen --report $R/o7-hold-$k.json > $log 2>&1
  echo "o7 hold=$k: rc=$? $(rg '^EXIT' $log | tail -1) gpu_allocations $(python3 -c "import json;print(json.load(open('$R/o7-hold-$k.json')).get('gpu_allocations'))") | $(rg '^ROUTE-HOLD .*add-frame|^TRANSPARENCY-GATE|^TRANSPARENCY-ACTIVATION' $log | cut -c1-110 | tr '\n' ' ')" | tee -a $V
done
echo "O7 DONE $(date '+%T')" | tee -a $V
shas end
echo "RESIDUAL DONE $(date '+%T')" | tee -a $V
