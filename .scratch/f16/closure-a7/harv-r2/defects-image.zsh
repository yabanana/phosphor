#!/bin/zsh
# Round 2b: the c3 override image of gate 43 (46c.G43-43-run-a7 --c3-override TransmissionTest={ROOT}/build/f16-defects/transmissiontest-rtoff/engine.png), made
# exactly as battery row 17.pre1 / 17.pre2 do (tools/f16_battery.py:4979-4986, `_transmission_capture`): TransmissionTest RT-off twice with the binary under
# test, the two PNGs byte-identical, then copied (engine.png, report.json) to build/f16-defects/transmissiontest-rtoff.
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171
R2=$W/build/f16-harvest-a7.noindex/r2
CORPUS=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus
BIN=$W/build/release/phosphor
cd $W || exit 2
rm -rf $R2/defects; mkdir -p $R2/defects/a $R2/defects/b
for d in a b; do
    python3 -I tools/gpu_lock.py $BIN --bench 4 --scene $CORPUS/TransmissionTest/glTF/TransmissionTest.gltf --corpus-rig 0,0 --render-path visibility --geometry-path mesh \
        --rt off --shadows csm --lighting legacy --gi off --reflections probes --ao off --lighting-denoise off --post --tonemap aces --upscaler native \
        --resolution 1024x768 --warmup 48 --frames 48 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync \
        --capture $R2/defects/$d/engine.png --report $R2/defects/$d/report.json > $R2/defects/$d/engine.log 2>&1
    echo "capture $d rc=$?"
done
cmp $R2/defects/a/engine.png $R2/defects/b/engine.png && echo "byte-identical" || { echo "NOT identical"; exit 1; }
mkdir -p $W/build/f16-defects/transmissiontest-rtoff
cp $R2/defects/a/engine.png $R2/defects/a/report.json $W/build/f16-defects/transmissiontest-rtoff/
ls -l $W/build/f16-defects/transmissiontest-rtoff | cut -c1-120
