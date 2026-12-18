#!/bin/zsh
# F15 ticket 24 closure battery (sequential; GPU jobs one at a time through the lock).  usage: closure_battery.sh OUTDIR
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
cd $R; O=$1; mkdir -p $O; L=(python3 $S/gpulock.py)
git rev-parse HEAD > $O/head.txt; git status --short > $O/status.txt
step(){ echo "$(date +%H:%M:%S) $1 exit $2" | tee -a $O/steps.txt; }
$L cmake --build build/release -j 8 > $O/build.log 2>&1; step build $?
shasum -a 256 build/release/phosphor build/release/shaders/phosphor.metallib build/release/shaders/phosphor-archive.metallib > $O/binary.sha256
ctest --test-dir build/release -j 4 > $O/ctest.log 2>&1; step ctest $?
zsh $S/syntax_check.sh > $O/syntax.log 2>&1; step syntax $?
BENCH8_ARGS="--instances 100000" $L tools/visual_check.sh build/release build/reference-f15-appB > $O/visual.log 2>&1; step visual $?
$L tools/variant_check.sh build/release > $O/variant.log 2>&1; step variant $?
EXTRA_ARGS="--geometry-path mesh --meshlet-cull off" $L tools/variant_check.sh build/release > $O/variant-mesh.log 2>&1; step variant-mesh $?
$L tools/archive_check.sh build/release build/reference-f15-appB > $O/archive.log 2>&1; step archive $?
$L tools/hitch_check.sh build/release > $O/hitch.log 2>&1; step hitch $?
$L zsh tools/f15_subsurface_overflow_check.sh build/release/phosphor $O/sss-overflow > $O/sss-overflow.log 2>&1; step sss-overflow $?
# Apple9 forced path on feature scenarios: API validation (+ shader validation without RT), report must show effective apple9.
for k in combo-all-lobes-sun subsurface-volumetric-sun layers-patch transmission-glass-behind-glass transmissive-shadow-pane-sun@rt; do
  args=($(python3 -c "
import sys,pathlib; sys.path.insert(0,'tools'); import f15_check as f
c=[str(x) for x in f.capture_command(pathlib.Path('build/release/phosphor'),'$k',pathlib.Path('$O/a9'))]
out=[];i=1
drop={'--capture-linear':1,'--capture-linear-frame':1,'--capture-linear-accumulate':1,'--capture-linear-signal':1,'--export-reference':1,'--export-reference-frame':1,'--report':1,'--pipeline-sync':0,'--debug-lighting':1}
while i<len(c):
    a=c[i]
    if a in drop: i+=1+drop[a]; continue
    out.append(a); i+=1
print(' '.join(out))"))
  sv=1; [[ " ${args[*]} " == *" --rt on "* ]] && sv=0
  for fam in native apple9; do
    extra=(); [[ $fam == apple9 ]] && extra=(--force-family apple9)
    if [[ $sv == 1 ]]; then envs=(MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1); else envs=(MTL_DEBUG_LAYER=1); fi
    $L env $envs build/release/phosphor $args $extra --frames 64 --report $O/a9-$k-$fam.json --capture $O/a9-$k-$fam.png > $O/a9-$k-$fam.log 2>&1
    rc=$?; v=$(grep -ci "validation error\|failed assertion" $O/a9-$k-$fam.log)
    step "apple9 $k $fam (sv=$sv, validation lines $v)" $rc
  done
  build/release/image_diff $O/a9-$k-native.png $O/a9-$k-apple9.png 2>&1 | tail -1 | sed "s/^/  $k native vs apple9: /" | tee -a $O/steps.txt
done
python3 tools/f15_check.py --run --expect green --reference-cache build/f15-check/t19int --out $O/f15-check > $O/f15-check.log 2>&1; step f15-check $?
echo done >> $O/steps.txt
