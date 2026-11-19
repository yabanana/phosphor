#!/bin/zsh
# F15 ticket 24: verification of the reflection_rt lite-payload fix (run under gpulock.py).
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
D=$R/build/d2-skips; O=$R/build/litefix; mkdir -p $O; cd $R
step(){ echo "$(date +%T) $1 exit $2" >> $O/steps.txt; }
ctest --test-dir build/release > $O/ctest.log 2>&1; step ctest $?
zsh $S/f15_exact.sh $D/s4 $O/exact-control > $O/exact-control.log 2>&1; step exact-control $?
zsh $S/f15_exact.sh build/release $O/exact-new > $O/exact-new.log 2>&1; step exact-new $?
for k in sponza-d2 cornell-restir cornell-clustered-ssr manylights-restir grid-sky; do
  echo "$k: $(build/release/image_diff $O/exact-control/$k.png $O/exact-new/$k.png | tail -1) | pfm $(cmp -s $O/exact-control/$k.pfm $O/exact-new/$k.pfm && echo identical || echo DIFFERENT)" >> $O/steps.txt
done
BENCH8_ARGS="--instances 100000" tools/visual_check.sh build/release build/reference-f15-appB > $O/visual.log 2>&1; step visual $?
tools/archive_check.sh build/release build/reference-f15-appB > $O/archive.log 2>&1; step archive $?
sleep 120
zsh $S/f15_d2_aba.sh $D/s0lite/phosphor $D/s4lite/phosphor $O/aba-s0lite-s4lite > $O/aba-s0lite-s4lite.log 2>&1; step aba-s0lite-s4lite $?
sleep 30
zsh $S/f15_d2_aba.sh $D/t03fe/phosphor $R/build/release/phosphor $O/aba-t03fe-final > $O/aba-t03fe-final.log 2>&1; step aba-t03fe-final $?
sleep 30
zsh $S/f15_d2_aba.sh $D/t03/phosphor $R/build/release/phosphor $O/aba-t03-final > $O/aba-t03-final.log 2>&1; step aba-t03-final $?
echo "done-timing $(date +%T)" >> $O/steps.txt
