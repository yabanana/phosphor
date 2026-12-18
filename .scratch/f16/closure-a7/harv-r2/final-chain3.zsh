#!/bin/zsh
# Round 2c (coordinator: drop the unjudged hold=tt block; script = 2522 judged-only descriptors; phase/f16 53208da3 merged): the re-verification.
# Each phase is one exclusive batch: tools/heavy_lock.py run --weight 2 OUTSIDE (it also holds the GPU lock file), tools/gpu_lock.py INSIDE
# (inner launches wait for foreign GPU processes only).  Run as:  zsh final-chain3.zsh   (no argument = all phases in order)
#   verify  : harvest-a7-round.zsh r2 verify = all 258 capture keys + 18 extra commands + 20 script keys (archive ON) into disc-after/,
#             then harvest-a7.py verify = the 8 plan runs (run007 tt 16 lines and run006 sheen 23 are the UNJUDGED expected misses)
#   o7      : the three O7 tt rigs (r7-o7-hold.sh o7-tt / o7-tt-delay / o7-tt-control) on the archive WITHOUT tt
#   visual  : visual_check --update (references of this binary) + archive_check
#   corpus  : the row-17 override image + the judged corpus columns c0 c1 c1x c2 c3 (c3-base) c4 + a9 with the real baselines
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acbc0d0f5605c4171
R2=$W/build/f16-harvest-a7.noindex/r2
O=$R2/r3
REF=$W/build/f16-harvest-a7.noindex/reference
H=.scratch/f16/closure-a7/harv-r2
cd $W || exit 2
mkdir -p $O
hv() { local n=$1; shift; python3 -I tools/heavy_lock.py run --weight 2 --holder harv:r2c-$n -- "$@"; }

phase=${1:-all}
if [[ $phase == all ]]; then
    for p in verify o7 visual corpus; do
        echo "== phase $p $(date -u +%FT%TZ)"
        hv $p zsh $0 $p
        echo "phase $p rc=$? $(date -u +%FT%TZ)"
    done
    echo "chain done" > $O/chain.done
    exit 0
fi

case $phase in
  verify)
    rm -rf $R2/disc-after-prev
    [[ -d $R2/disc-after ]] && mv $R2/disc-after $R2/disc-after-prev
    zsh .scratch/f16/closure-a7/harvest-a7-round.zsh r2 --bin build/release/phosphor --keys "$(cat $H/keys-r2.txt)" \
        --extra-cmds $H/extra-cmds-r2.json --captures-all verify > $O/verify.out 2>&1
    echo "verify rc=$?" >> $O/verify.out ;;
  o7)
    rm -rf $R2/o7 $R2/o7.out; mkdir -p $R2/o7
    for c in o7-tt o7-tt-delay o7-tt-control; do
        python3 -I tools/gpu_lock.py zsh .scratch/f16/closure-a7/r7-o7-hold.sh $W/build/release/phosphor $R2/o7 $c >> $R2/o7.out 2>&1
        echo "o7 $c rc=$?" >> $R2/o7.out
    done ;;
  visual)
    python3 -I tools/gpu_lock.py bash tools/visual_check.sh build/release $REF --update > $O/visual-check.out 2>&1
    echo "visual_check --update rc=$? $(date -u +%T)" >> $O/visual-check.out
    python3 -I tools/gpu_lock.py bash tools/archive_check.sh build/release $REF > $O/archive-check.out 2>&1
    echo "archive_check rc=$? $(date -u +%T)" >> $O/archive-check.out ;;
  corpus)
    zsh $R2/defects-image.zsh > $O/defects-image.out 2>&1
    echo "defects rc=$?" >> $O/defects-image.out
    zsh $R2/corpus-judged-final.zsh > $O/corpus-judged-final.out 2>&1
    echo "corpus rc=$?" >> $O/corpus-judged-final.out ;;
  *) echo "unknown phase $phase"; exit 2 ;;
esac
