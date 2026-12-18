#!/bin/zsh
# Round 2b: the judged corpus columns of gate 43 on the rebased binary, one column per invocation in the order of 46c.G43-43-run-a7 /
# 46c.G43-43-apple9-a7, with the REAL baselines of the main worktree and the c3 override image made as row 17.pre1/pre2 do
# (build/f16-defects/transmissiontest-rtoff, defects-image.zsh).  The column c3 includes its folder c3-base (the base binary).
# Round 2c: under tools/heavy_lock.py --weight 2 the heavy hold owns /tmp/phosphor-gpu-verification.lock, and tools/f16_corpus.py takes that file with its own non-blocking
# flock (corpus.gpu_lock), so it saw "busy" for 16 min; --gpu-lock points it at a private file (the heavy hold gives the exclusivity; running GPU processes are still waited for).
# The diag columns are is_diag (tools/f16_corpus.py:343): not judged, skipped (coordinator).
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171
R2=$W/build/f16-harvest-a7.noindex/r2
CORPUS=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus
ROOT=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16
BASE=(--base-binary $ROOT/build/f16-base/phosphor --baseline $ROOT/build/f16-baseline/corpus --apple9-baseline $ROOT/build/f16-baseline/corpus-apple9 --manifest $ROOT/build/f16-baseline/MANIFEST.json)
OVR=(--c3-override TransmissionTest=$W/build/f16-defects/transmissiontest-rtoff/engine.png)
cd $W || exit 2
retry_busy() { local rc; while true; do "$@"; rc=$?; (( rc == 4 )) || return $rc; echo "  busy (exit 4), retry in 20 s $(date -u +%H:%M:%SZ)"; sleep 20; done; }
out=$R2/disc-after
for c in c3 c1 c2 c4 c0 c1x; do
    retry_busy python3 -I tools/f16_corpus.py --run --columns $c --corpus $CORPUS --binary $W/build/release/phosphor $BASE $OVR --out $out/corpus --gpu-lock $R2/corpus-own.lock \
        --wait-busy-minutes 120 > $out/corpus-native-$c.log 2>&1
    echo "f16_corpus native $c rc=$? $(date -u +%T)"
done
retry_busy python3 -I tools/f16_corpus.py --apple9 --columns a9 --corpus $CORPUS --binary $W/build/release/phosphor $BASE --out $out/corpus --gpu-lock $R2/corpus-own.lock \
    --wait-busy-minutes 120 > $out/corpus-apple9-a9.log 2>&1
echo "f16_corpus apple9 a9 rc=$? $(date -u +%T)"
echo "judged corpus done"
