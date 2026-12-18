#!/bin/zsh
# F15 ticket 24: lite-payload reflection probe (s4lite) exactness, then a 6-replica interleaved rotation t03 / t03fe / s0 / s4 / s4lite.
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
D=$R/build/d2-skips; cd $R
echo "start2 $(date +%T)" >> $D/steps.txt
SPONZA=/Users/danielsan/Documents/phosphor/assets/sponza/Sponza.gltf
EX=(--scene $SPONZA --bench 4 --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --resolution 1280x720 --day-length 64 --fixed-timestep --offscreen --no-ui --no-vsync --no-gpu-timing --render-path visibility)
env -u MTL_SHADER_VALIDATION MTL_DEBUG_LAYER=1 $D/s4lite/phosphor $EX --warmup 48 --frames 1 --capture $D/exact/s4lite.png > $D/exact/s4lite.log 2>&1
echo "$(date +%T) exact s4lite exit $? | $($R/build/release/image_diff $D/exact/s4.png $D/exact/s4lite.png | tail -1)" >> $D/steps.txt
$D/s4lite/phosphor $EX --warmup 44 --frames 4 --debug-lighting 4 > $D/exact/s4lite-counters.log 2>&1
echo "$(date +%T) counters s4lite exit $? | $(grep 'back-face continuations' $D/exact/s4lite-counters.log | tail -2 | tr '\n' ' ')" >> $D/steps.txt
sleep 60
zsh $S/f15_d2_rotation.sh $D/rot6 6 t03=$D/t03/phosphor t03fe=$D/t03fe/phosphor s0=$D/s0/phosphor s4=$D/s4/phosphor s4lite=$D/s4lite/phosphor > $D/rot6.log 2>&1
echo "$(date +%T) rotation exit $?" >> $D/steps.txt
echo "done2 $(date +%T)" >> $D/steps.txt
