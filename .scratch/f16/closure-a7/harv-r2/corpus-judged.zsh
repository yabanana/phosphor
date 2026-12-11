#!/bin/zsh
# Round 2: the judged corpus columns of gate 43, one column per invocation in the order of 46c.G43-43-run-a7 / 46c.G43-43-apple9-a7
# (the diag column needs complete c0, c1, c1x), on the round-2 archive.  f16_corpus.py locks itself and exits 4 while the GPU is busy.
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171
R2=$W/build/f16-harvest-a7.noindex/r2
CORPUS=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus
cd $W || exit 2
# the frozen baselines and the base binary live in the main worktree (46c.G43-43-run-a7 passes {ROOT}/build/f16-base/phosphor)
ROOT=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16
BASE=(--base-binary $ROOT/build/f16-base/phosphor --baseline $ROOT/build/f16-baseline/corpus --apple9-baseline $ROOT/build/f16-baseline/corpus-apple9 --manifest $ROOT/build/f16-baseline/MANIFEST.json)
retry_busy() { local rc; while true; do "$@"; rc=$?; (( rc == 4 )) || return $rc; echo "  busy (exit 4), retry in 20 s $(date -u +%H:%M:%SZ)"; sleep 20; done; }
out=$R2/disc-after
for c in c0 c1 c1x c2 c3 c4 diag; do
    retry_busy python3 -I tools/f16_corpus.py --run --columns $c --corpus $CORPUS --binary $W/build/release/phosphor $BASE --out $out/corpus \
        --wait-busy-minutes 120 > $out/corpus-native-$c.log 2>&1
    echo "f16_corpus native $c rc=$? $(date -u +%T)"
done
for c in a9 diag; do
    retry_busy python3 -I tools/f16_corpus.py --apple9 --columns $c --corpus $CORPUS --binary $W/build/release/phosphor $BASE --out $out/corpus \
        --wait-busy-minutes 120 > $out/corpus-apple9-$c.log 2>&1
    echo "f16_corpus apple9 $c rc=$? $(date -u +%T)"
done
echo "judged corpus done"
