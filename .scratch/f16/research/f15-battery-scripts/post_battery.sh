#!/bin/zsh
# After final_v2.sh: rebuild the archive with the +2 corpus tile pipelines (740b6b7), re-run what depends on the archive, re-freeze final3.
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
cd $R; O=build/final2; D=$O/dummy.lock; G=(python3 $S/gpulock.py); PY=(uv run --offline --no-project --python 3.13 --with numpy python -I)
export KHRONOS_CORPUS_DIR=$R/build/khronos-corpus
cond(){ pgrep -f "mitsuba" >/dev/null && echo "Mitsuba running" || echo "quiet: no Mitsuba"; }
step(){ echo "$(date +%H:%M:%S) POST $1 exit $2 [$(cond)]" | tee -a $O/steps.txt; }
git rev-parse HEAD > $O/head-post.txt
(time cmake --build build/release) > $O/build-post.log 2>&1; step "rebuild (archive only expected)" $?
grep -c "metal-tt\|Generating\|Linking" $O/build-post.log | sed 's/^/  build lines: /' | tee -a $O/steps.txt
shasum -a 256 build/release/phosphor build/release/shaders/phosphor.metallib build/release/shaders/phosphor-archive.metallib > $O/binary-post.sha256
awk '{print "  " substr($1,1,16), $2}' $O/binary-post.sha256 | tee -a $O/steps.txt
ctest --test-dir build/release -j 4 > $O/ctest-post.log 2>&1; step "ctest $(grep -oE '[0-9]+% tests passed out of [0-9]+' $O/ctest-post.log)" $?
$G tools/archive_check.sh build/release build/reference-f15-final > $O/archive-post.log 2>&1; step "archive_check" $?
$G $PY tools/f15_corpus.py --run --gpu-lock $D --out $O/corpus-post > $O/corpus-post.log 2>&1; step "Khronos corpus ($(grep -c ' rendered ' $O/corpus-post.log) rendered, misses: $(grep -oE 'misses [1-9][0-9]*' $O/corpus-post.log | wc -l | tr -d ' ') models with a miss)" $?
$G $PY tools/f15_corpus.py --validate --gpu-lock $D --out $O/corpus-post > $O/corpus-post-validate.log 2>&1; step "Khronos corpus validate" $?
rm -rf build/d2-final/final3 && mkdir -p build/d2-final/final3 && cp -c build/release/phosphor build/d2-final/final3/phosphor && cp -c -R build/release/shaders build/d2-final/final3/; step "re-freeze final3 ($(shasum -a 256 build/d2-final/final3/shaders/phosphor-archive.metallib | cut -c1-16))" $?
echo "post done $(date)" | tee -a $O/steps.txt
