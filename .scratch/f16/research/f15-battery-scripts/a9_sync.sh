#!/bin/zsh
# F15 round 5: the forced-Apple9 rows re-run with --pipeline-sync (no base-pipeline fallback frames), native vs apple9, on 991b2f95.
# Same command construction as final_v5.sh (f15_check capture command minus capture/report flags), same validation environment;
# the only change is --pipeline-sync kept.  One GPU process at a time (gpulock).
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad
R=/Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51; cd $R
B=build/release/phosphor; O=build/a9-sync; mkdir -p $O; L=$O/steps.txt
shasum -a 256 $B build/release/shaders/phosphor.metallib build/release/shaders/phosphor-archive.metallib | awk '{print substr($1,1,16), $2}' >> $L
PYM=(uv run --offline --no-project --python 3.13 --with pillow --with numpy python -I)
for k in combo-all-lobes-sun subsurface-volumetric-sun layers-patch transmission-glass-behind-glass transmissive-shadow-pane-sun@rt texture-coat-sun; do
  args=($(python3 -c "
import sys,pathlib; sys.path.insert(0,'tools'); import f15_check as f
c=[str(x) for x in f.capture_command(pathlib.Path('$B'),'$k',pathlib.Path('$O/x'))]
out=[];i=1
drop={'--capture-linear':1,'--capture-linear-frame':1,'--capture-linear-accumulate':1,'--capture-linear-signal':1,'--export-reference':1,'--export-reference-frame':1,'--report':1,'--debug-lighting':1}
while i<len(c):
    a=c[i]
    if a in drop: i+=1+drop[a]; continue
    out.append(a); i+=1
print(' '.join(out))"))
  [[ " ${args[*]} " == *" --pipeline-sync "* ]] || args+=(--pipeline-sync)
  sv=1; [[ " ${args[*]} " == *" --rt on "* ]] && sv=0
  for fam in native apple9; do
    extra=(); [[ $fam == apple9 ]] && extra=(--force-family apple9)
    if [[ $sv == 1 ]]; then envs=(MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1); else envs=(MTL_DEBUG_LAYER=1); fi
    python3 $S/gpulock.py env $envs $B $args $extra --frames 64 --report $O/$k-$fam.json --capture $O/$k-$fam.png > $O/$k-$fam.log 2>&1
    rc=$?
    echo "$(date +%H:%M:%S) $k $fam (sv=$sv) exit $rc fallbackDraws $(jq '.pipelines.measured.fallbackDraws' $O/$k-$fam.json) validation $(grep -ci 'validation error\|failed assertion' $O/$k-$fam.log) effective $(jq -r '.hardware.effective_family // .hardware.effective // empty' $O/$k-$fam.json | head -c 40)" | tee -a $L
  done
  $PYM - $O/$k-native.png $O/$k-apple9.png <<'EOF' | tee -a $L
import sys,numpy as np
from PIL import Image
a=np.asarray(Image.open(sys.argv[1])).astype(int); b=np.asarray(Image.open(sys.argv[2])).astype(int)
d=np.abs(a-b)[...,:3].max(axis=2)
print(f"  {sys.argv[1].split('/')[-1][:-11]} native vs apple9 (--pipeline-sync): {int((d>0).sum())} px differ, max delta {int(d.max())}")
EOF
done
echo "$(date +%H:%M:%S) done" >> $L
