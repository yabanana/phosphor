#!/bin/zsh
# Round 2b, second chain (the first one was stopped between two phosphor runs while the round-1 legacy corpus columns, D16 unjudged, waited >20 min
# for the GPU lane behind other agents' exclusive batches): the 8 plan runs, the row-17 style override image, the judged corpus columns
# (c3 with c3-base first), the O7 tt rigs.
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171
R2=$W/build/f16-harvest-a7.noindex/r2
cd $W || exit 2
python3 -I .scratch/f16/closure-a7/harvest-a7.py r2 verify build/release/phosphor --tag after > $R2/verify-plan.out 2>&1
echo "verify plan rc=$?" >> $R2/verify-plan.out
retry_busy() { local rc; while true; do "$@"; rc=$?; (( rc == 4 )) || return $rc; sleep 20; done; }
zsh $R2/defects-image.zsh > $R2/defects-image.out 2>&1
echo "defects rc=$?" >> $R2/defects-image.out
zsh $R2/corpus-judged-final.zsh > $R2/corpus-judged-final.out 2>&1
mkdir -p $R2/o7
for c in o7-tt o7-tt-delay o7-tt-control; do
    retry_busy python3 -I tools/gpu_lock.py zsh .scratch/f16/closure-a7/r7-o7-hold.sh $W/build/release/phosphor $R2/o7 $c >> $R2/o7.out 2>&1
    echo "o7 $c rc=$?" >> $R2/o7.out
done
echo "chain done" > $R2/final-chain.done
