#!/bin/zsh
# Round 2, rest of the judged corpus columns (the diag columns are is_diag = not judged, f16_corpus.py:343, and were left out after waiting
# 25 min behind another agent's exclusive GPU batch): Apple9 column a9 (46c.G43-43-apple9-a7) and native column c3 (46c.G43-43-run-a7;
# the f16-defects override image of that step does not exist in this checkout, the frozen baseline capture of TransmissionTest stands in).
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171
R2=$W/build/f16-harvest-a7.noindex/r2
CORPUS=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus
ROOT=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16
BASE=(--base-binary $ROOT/build/f16-base/phosphor --baseline $ROOT/build/f16-baseline/corpus --apple9-baseline $ROOT/build/f16-baseline/corpus-apple9 --manifest $ROOT/build/f16-baseline/MANIFEST.json)
cd $W || exit 2
retry_busy() { local rc; while true; do "$@"; rc=$?; (( rc == 4 )) || return $rc; echo "  busy (exit 4), retry in 20 s $(date -u +%H:%M:%SZ)"; sleep 20; done; }
retry_busy python3 -I tools/f16_corpus.py --apple9 --columns a9 --corpus $CORPUS --binary $W/build/release/phosphor $BASE --out $R2/disc-after/corpus \
    --wait-busy-minutes 120 > $R2/disc-after/corpus-apple9-a9.log 2>&1
echo "f16_corpus apple9 a9 rc=$? $(date -u +%T)"
retry_busy python3 -I tools/f16_corpus.py --run --columns c3 --corpus $CORPUS --binary $W/build/release/phosphor $BASE \
    --c3-override TransmissionTest=$ROOT/build/f16-baseline/corpus/captures/TransmissionTest/engine.png --out $R2/disc-after/corpus \
    --wait-busy-minutes 120 > $R2/disc-after/corpus-native-c3.log 2>&1
echo "f16_corpus native c3 rc=$? $(date -u +%T)"
echo "judged corpus done"
