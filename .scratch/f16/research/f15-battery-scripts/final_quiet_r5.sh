#!/bin/zsh
# F15 round-5 FINAL quiet window on the frozen final binary build/d2-final/final5 (= build/release at the final tip, sha256 in binaries.sha256).
# Owner 2026-11-16: timing only on a quiet machine (Mitsuba finished or paused, no other GPU job); every line records the condition.
cd /Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
F=build/d2-final/final5/phosphor; D=build/d2-skips; O=build/d2-final; C=build/f15-costs-r5; mkdir -p $C
PY=(uv run --offline --no-project --python 3.13 --with numpy python -I)
export KHRONOS_CORPUS_DIR=$PWD/build/khronos-corpus
cond(){ local m; m=$(pgrep -f "f13_reference_clip.py|mitsuba" | head -1); [[ -z $m ]] && echo "quiet: no Mitsuba, load $(uptime | gsed 's/.*averages: //')" || echo "Mitsuba PID $m state $(ps -o stat= -p $m), load $(uptime | gsed 's/.*averages: //')"; }
step(){ echo "$(date +%H:%M:%S) $1 exit $2 [$(cond)]" | tee -a $C/steps.txt; }
shasum -a 256 $F build/d2-final/final5/shaders/phosphor.metallib build/d2-final/final5/shaders/phosphor-archive.metallib > $C/binaries.sha256
echo "start $(date) [$(cond)] battery $(pmset -g batt | tail -1 | cut -c1-60)" | tee -a $C/steps.txt
python3 $S/gpulock.py tools/hitch_check.sh build/d2-final/final5 > $C/hitch.log 2>&1; step "hitch ($(grep -h '^SWITCH' $C/hitch.log | head -1))" $?
python3 $S/gpulock.py zsh $S/f15_d2_rotation.sh $O/rot-r5 3 t03=$D/t03/phosphor finalMS=$O/finalMS/phosphor final5=$F > $O/rot-r5.log 2>&1; step "D2 rotation" $?
python3 $S/rot_summary.py $O/rot-r5 t03:final5 finalMS:final5 t03:finalMS >> $O/rot-r5.log 2>&1
$PY tools/f15_costs.py run --binary $F --only t1-transmission-chess-backlight --out $C/trans-final5 > $C/trans-final5.log 2>&1; step "transmission t1" $?
python3 $S/gpulock.py zsh $S/walk_glass2.sh $C/walk-glass2 3 $F > $C/walk-glass2.log 2>&1; step "walk with glass (pane) vs open (same binary)" $?
python3 $S/gpulock.py zsh $S/walk_timing.sh $C/walk 3 $F > $C/walk.log 2>&1; step "walk fixture" $?
# Ticket 23: per-layer resolve and the binning decision (>= 5 % rule) on the exact module: terrain arms with --binning, chess rigs t6.
$PY tools/f15_layers_timing.py run --binary $F --terrain-textures build/terrain-materials --binning --out $C/layers-cc0 > $C/layers-cc0.log 2>&1; step "layers (with --binning)" $?
$PY tools/f15_costs.py run --binary $F --only t6-binning-chess-backlight,t6-binning-chess-shadow,t6-binning-chess-sidelight --out $C/binning-chess > $C/binning-chess.log 2>&1; step "binning chess t6" $?
# F15.2 budget "archive build time +<= 25 %" (class pipelines' share): metal-tt on the final archive with / without the RESOLVE_BIN pipelines,
# interleaved, 2 rounds x 3 runs (a build-time measure; the 15:2x pre-run on a loaded machine: full 90.6 s / no-bin 77.3 s, round 2 stopped for battery).
T=build/final5-tt; mkdir -p $T; [[ -f $T/nobin.mtl4-json ]] || python3 $S/nobin_script.py $T/nobin.mtl4-json > $T/nobin.json
for r in 1 2; do for a in full nobin; do s=shaders/pipelines.mtl4-json; [[ $a == nobin ]] && s=$T/nobin.mtl4-json
  python3 tools/archive_build_time.py --build-dir build/release --runs 3 --script $s > $T/quiet-$a-$r.json 2>> $T/quiet.log; step "metal-tt $a round $r ($(python3 -c "import json;d=json.load(open('$T/quiet-$a-$r.json'));print(d['median_s'],'s',d['archive_bytes'],'B')" 2>/dev/null))" $?
done; done
echo "end $(date) [$(cond)] battery $(pmset -g batt | tail -1 | cut -c1-60)" | tee -a $C/steps.txt
