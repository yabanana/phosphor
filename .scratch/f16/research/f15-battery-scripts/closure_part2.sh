#!/bin/zsh
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
cd $R; O=build/closure-battery
python3 $S/gpulock.py cmake --build build/release -j 8 > $O/build2.log 2>&1; echo "$(date +%H:%M:%S) build2 exit $?" | tee -a $O/steps.txt
git rev-parse HEAD > $O/head2.txt; shasum -a 256 build/release/phosphor build/release/shaders/phosphor.metallib > $O/binary2.sha256
while true; do
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --expect green --binary build/release/phosphor --out $O/f15-check2 --reference-cache $R/build/f15-check/t19int > $O/f15-check2.log 2>&1
  rc=$?; [[ $rc -eq 4 ]] && { rm -rf $O/f15-check2; sleep 60; continue; }; break
done
echo "$(date +%H:%M:%S) f15-check exit $rc" | tee -a $O/steps.txt
zsh $S/f15_corpus_closure.sh > $O/corpus.out 2>&1; echo "$(date +%H:%M:%S) corpus script exit $?" | tee -a $O/steps.txt
