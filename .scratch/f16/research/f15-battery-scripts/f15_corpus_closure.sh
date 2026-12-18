#!/bin/zsh
# F15 ticket 24: complete F13/F14 corpus on the closure tree (same cases,
# references and ROI as the F13/F14 closure final4 run on c8ca350's parent).
set -e
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
[[ -e $R/build/f15-corpus-closure ]] && { echo "output exists"; exit 2; }
O=/Users/danielsan/Documents/phosphor/build/f13-reference-clips-20261110
P=$R/build/f15-corpus-closure
cd $R
python3 tools/f13_f14_check.py --out $P --roi-config $O/roi-config-d4-fallback.json | tail -1
ARGS=()
for S in mirror roughness moving-light disocclusion; do for V in raw custom rt8-control; do ARGS+=(--case $S-$V=$O/$S-k8/clip-k8); done; done
ARGS+=(--case metalfx-fallback=$O/roughness-k8/clip-k8)
for V in raw custom rt8-control ssr-custom; do ARGS+=(--case rough-emitter-$V=$O/rough-emitter/clip); done
for C in probe-box-t0 negative-f13-probe-parallax probe-box-rt-capture; do ARGS+=(--case $C=$O/probe-box/clip); done
for C in ao-cavity-gtao ao-cavity-rtao; do ARGS+=(--case $C=$O/ao-cavity/clip); done
python3 tools/f13_reference_clip.py refs $P/frozen-manifest.json $ARGS --out $P/refs.json
git -C $R rev-parse HEAD > $P/head.txt; git -C $R diff > $P/worktree.diff
shasum -a 256 build/release/phosphor build/release/shaders/phosphor.metallib > $P/binary.sha256
cp $O/roi-config-d4-fallback.json $P/
set +e
while true; do python3 tools/f13_f14_check.py --run --manifest $P/frozen-manifest.json --out $P --references $P/refs.json > $P.log 2>&1; rc=$?; [[ $rc -eq 4 ]] && { sleep 60; continue; }; break; done; echo "corpus exit $rc" >> $P.log; find $P -name "*.pfm" -delete
tail -4 $P.log
