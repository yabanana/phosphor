#!/bin/zsh
# R7 review round: the flip rig (route-toggle/routed=1[/blend=1]) on the new binary, inside ONE tools/gpu_lock.py hold (the caller).
#   flip_runs.sh STEP...   steps: valid overflow activation o7 control gi
set -u
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor/1597acae-cc91-42e7-b254-a2edb4a749ce/scratchpad
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acb8f80866a1d8b32
B=$W/build/release
O=$S/flip
mkdir -p $O
cd $W
COMMON=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
        --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
        --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto)
VAL=(env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog)
OVF=(--debug-meshlets 1 --debug-meshlets-corrupt count)
judge() { # log: EXIT line, validation-looking lines, GPU scene check lines, guide lines
  local log=$1
  echo "--- $(basename $log): $(rg '^EXIT' $log | tail -1) | non-INFO lines $(rg -v '^\[INFO\]' $log | rg -ic 'error|fault|validation|assert|abort|fail' ) | $(rg -c 'GPU scene' $log) GPU-scene lines"
  rg -i 'error|fault|assert|abort|fail' $log | rg -v '^\[INFO\]' | sort | uniq -c | head -8
  rg -i 'GPU scene' $log | sort | uniq -c | head -4
  rg 'Lobe guide|LOBE-GUIDE|TRANSPARENCY-ACTIVATION|keyDrops|twin not final|deferred' $log | cut -c1-200 | sort | uniq -c | head -12
}
for step in $@; do
  echo "=== $step $(date +%T)"
  case $step in
    valid)
      for rig in route-toggle/routed=1/blend=1 route-toggle/routed=1; do
        log=$O/valid-${rig//\//_}.log
        $VAL $B/phosphor $COMMON --material-scenario $rig --material-toggle-every 30 --frames 200 --warmup 0 --debug-gpu-scene 10 --offscreen > $log 2>&1
        echo "rc=$?"; judge $log
      done;;
    overflow)
      for rig in route-toggle/routed=1/blend=1 route-toggle/routed=1; do
        log=$O/overflow-${rig//\//_}.log
        $VAL $B/phosphor $COMMON $OVF --material-scenario $rig --material-toggle-every 30 --frames 200 --warmup 0 --debug-gpu-scene 10 --offscreen > $log 2>&1
        echo "rc=$?"; judge $log
      done;;
    activation)
      for rig in route-toggle/routed=1/blend=1 route-toggle/routed=1; do
        log=$O/activation-${rig//\//_}.log
        bash tools/f16_activation_check.sh $B 600 $COMMON --material-scenario $rig --material-toggle-every 20 > $log 2>&1
        echo "rc=$?"; tail -3 $log
      done;;
    o7)
      for pair in "route-toggle/routed=1/blend=1 1" "route-toggle/routed=1 0"; do
        rig=${pair% *}; n=${pair#* }
        log=$O/o7-${rig//\//_}.log
        env PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 $B/phosphor $COMMON --material-scenario $rig --material-toggle-every 30 --frames 240 --warmup 120 --offscreen \
            --report $O/o7-${rig//\//_}.json > $log 2>&1
        echo "rc=$? $(rg '^EXIT' $log | tail -1) gpu_allocations $(python3 -c "import json,sys;print(json.load(open('$O/o7-${rig//\//_}.json')).get('gpu_allocations'))")"
        python3 -I tools/f16_guide_allocations.py $log --expect-activations $n; echo "allocations tool rc=$?"
      done;;
    control)
      # negative control of the O7 step: the first activation inside the measured frames must FAIL the listing (measured 1) and
      # report gpu_allocations > 0.
      rig=route-toggle/routed=1/blend=1; log=$O/control.log
      env PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 $B/phosphor $COMMON --material-scenario $rig --material-toggle-every 30 --frames 120 --warmup 10 --offscreen \
          --report $O/control.json > $log 2>&1
      echo "rc=$? $(rg '^EXIT' $log | tail -1) gpu_allocations $(python3 -c "import json;print(json.load(open('$O/control.json')).get('gpu_allocations'))")"
      python3 -I tools/f16_guide_allocations.py $log --expect-activations 1; echo "allocations tool rc=$? (expected 1)";;
    gi)
      for rig in route-toggle/routed=1/blend=1/thin=1 route-toggle/routed=1/thin=1; do
        log=$O/gi-${rig//\//_}.log
        $B/phosphor $COMMON --thin-gi-back on --material-scenario $rig --frames 8 --warmup 0 --offscreen --dump-graph $O/gi-${rig//\//_}.dot > $log 2>&1
        echo "rc=$? $(rg '^EXIT' $log | tail -1) $rig: $(rg -o 'GI back irradiance \(thin subsurface, [a-z ]+\)' $O/gi-${rig//\//_}.dot | sort -u | tr '\n' ' ')"
      done;;
  esac
done
echo "FLIP DONE $(date +%T)"
