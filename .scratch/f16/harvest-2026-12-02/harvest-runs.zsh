#!/bin/zsh
# F16 targeted harvest prep runs (plan: scratchpad/harvest-plan.md, orchestrator decisions Q1-Q9 in harvest-decisions.md).
# One GPU process at a time, each under the weight-2 heavy lock (the GPU process watch exempts it). Skips runs whose RAW exists.
set -u
cd /Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16 || exit 2
H=build/f16-harvest/prep
BIN=build/f16-reference/phosphor
mkdir -p $H/raw $H/logs
[[ -e $H/pipelines.before.mtl4-json ]] || cp shaders/pipelines.mtl4-json $H/pipelines.before.mtl4-json

PROC=(--scene procedural --bench 2)
VIS=(--render-path visibility --geometry-path mesh)
UNLIT=(--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off)
UNLIT_C=(--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom)
TAIL8=(--post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync)
OVF=(--debug-meshlets 1 --debug-meshlets-corrupt count)
LIT_EXTRA=(--lighting-seed 1 --specular-ms on --atmosphere off --fog off --clouds off)
R11=(--specular-ms on --lighting-seed 1 --transmission raster)
B38=(--resolution 1280x720 --frames 32 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync)
U=(--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off)
R=(--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off)
VC=build/f16-assets/14b/vc-lit-blend-alpha1/plane.gltf

run() {
    local name=$1 want=$2; shift 2
    if [[ -s $H/raw/$name.json ]]; then echo "$name skip (raw exists)"; return; fi
    python3 -I tools/heavy_lock.py run --weight 2 --holder harvest:$name -- "$@" --harvest-pipelines $H/raw/$name.json > $H/logs/$name.log 2>&1
    local rc=$?
    local ex=$(grep -E '^EXIT -?[0-9]+$' $H/logs/$name.log | tail -1)
    echo "$name rc=$rc ${ex:-NO-EXIT-LINE} want=$want raw=$([[ -s $H/raw/$name.json ]] && echo yes || echo no) $(date -u +%H:%M:%SZ)"
}
rest() { python3 -I tools/battery_pause.py --rest 120 --low 40 --high 60 > /dev/null 2>&1; echo "rest done $(date -u +%H:%M:%SZ)"; }

echo "harvest start $(date -u +%FT%TZ) head $(git rev-parse --short HEAD)"
# Block T (required)
run h1 1 $BIN $PROC --material-scenario oit-planes-4 $VIS $UNLIT $TAIL8 --transparency on $OVF
run h10 0 $BIN $PROC --material-scenario pyr-checker $VIS $UNLIT --post --upscaler native --resolution 1280x720 --frames 4 --warmup 0 \
    --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-opaque-pyramid --capture-linear $H/logs/level3.pfm \
    --capture-linear-frame 3 --capture-linear-signal opaque-pyramid --capture-linear-level 3 --report $H/logs/report-level3.json
# Block P (required; brief rigs 34 and 35a sun-rt-off instead of the untested merged rig, Q4)
run h11a 0 $BIN $PROC --material-scenario particles-bounce $VIS $UNLIT --post --upscaler native --resolution 1280x720 --frames 64 \
    --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --particle-capacity 4096 --particle-sort on
run h11b 0 $BIN $PROC --material-scenario particles-lit-sun $VIS --rt off --shadows csm --lighting legacy --gi off --reflections off --ao off \
    --lighting-denoise custom --post --upscaler native --resolution 1280x720 --frames 32 --warmup 0 --fixed-timestep --no-ui --no-vsync \
    --no-gpu-timing --pipeline-sync --transparency on --particle-capacity 4096 --particle-sort on --lighting-seed 1
rest
# Block D (required; 38b2 ticket table + 38c vc + 41 attached)
run d1 0 $BIN $PROC $VIS $B38 --material-scenario decal-footprint-unlit $U
run d2 0 $BIN $PROC $VIS $B38 --material-scenario decal-footprint $R
run d3 0 $BIN $PROC $VIS $B38 --material-scenario decal-footprint $R --material-binning on
run d4 0 $BIN $PROC $VIS $B38 --material-scenario decal-footprint-unlit $U --material-binning on
run d5 0 $BIN $PROC $VIS $B38 --material-scenario decal-features-restir $R
run d6 0 $BIN $PROC $VIS $B38 --material-scenario decal-features-unlit $U
run d7 0 $BIN $PROC $VIS $B38 --material-scenario decal-footprint-vc $R
run d8 0 $BIN $PROC $VIS $B38 --material-scenario decal-attached $R
rest
# Coverage (D3 (a): constant-28 pipelines of the W10-R5 coverage entries)
run h2 1 $BIN $PROC --material-scenario oit-planes-4/light=1 $VIS --rt on --shadows rt --lighting clustered --gi off --reflections off \
    --ao off --lighting-denoise off $TAIL8 --transparency on $OVF
run h3 0 $BIN $PROC --material-scenario lit-grid-alpha1 $VIS $UNLIT $TAIL8 --transparency on $LIT_EXTRA
run h4 0 $BIN --scene $VC --bench 4 $VIS $UNLIT $TAIL8 --transparency on --corpus-rig 0,0 $LIT_EXTRA
run h5 0 $BIN $PROC --material-scenario lit-textured-alpha1 $VIS $UNLIT $TAIL8 --transparency on $LIT_EXTRA
run h6 0 $BIN $PROC --material-scenario lit-shadow-alpha1 $VIS --rt off --shadows csm --shadow-map-size 8192 --lighting legacy --gi off \
    --reflections off --ao off --lighting-denoise off $TAIL8 --transparency on $LIT_EXTRA
run h7 0 $BIN --scene $VC --bench 4 $VIS --rt off --shadows csm --lighting legacy --gi off --reflections off --ao off --lighting-denoise off \
    $TAIL8 --transparency on --corpus-rig 0,0 $LIT_EXTRA
rest
run h8 0 $BIN $PROC --material-scenario route-glass $VIS $UNLIT_C --post --upscaler native --resolution 1280x720 --frames 4 --warmup 0 \
    --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transmission raster
run h9a 0 $BIN $PROC --material-scenario ras-thin-rough $VIS $UNLIT_C $TAIL8 --transparency on $R11
run h9b 0 $BIN $PROC --material-scenario ras-volume-slab $VIS $UNLIT_C $TAIL8 --transparency on $R11
run h9c 0 $BIN $PROC --material-scenario ras-foreground $VIS $UNLIT_C $TAIL8 --transparency on $R11
run h9d 0 $BIN $PROC --material-scenario ras-liquid-flat-bed $VIS $UNLIT_C $TAIL8 --transparency on --specular-ms on --lighting-seed 1 --transmission auto
run h9e 0 $BIN $PROC --material-scenario ras-dispersion $VIS $UNLIT_C $TAIL8 --transparency on $R11
echo "harvest end $(date -u +%FT%TZ)"
