#!/bin/zsh
# F15 ticket 24: Sponza D2 interleaved rotation over several binaries (same command as f15_d2_aba.sh), order reversed every replica.
# usage: f15_d2_rotation.sh OUTDIR REPS NAME=BIN [NAME=BIN ...]
set -e
R=$1; N=$2; shift 2; mkdir -p $R
typeset -a names bins; for a in "$@"; do names+=(${a%%=*}); bins+=(${a#*=}); done
shasum -a 256 ${bins[@]} > $R/binaries.sha256
BASE=(--scene /Users/danielsan/Documents/phosphor/assets/sponza/Sponza.gltf --bench 4 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui --no-vsync --resolution 1920x1080 --frames 256 --warmup 128 --gpu-timing-serial --day-length 64)
for rep in $(seq 1 $N); do
  order=($(seq 1 ${#names}))
  (( rep % 2 == 0 )) && order=(${(Oa)order})
  for i in $order; do
    pgrep -x phosphor >/dev/null && { echo "another phosphor running"; exit 3; }
    ${bins[$i]} $BASE --report $R/$rep-${names[$i]}.json > $R/$rep-${names[$i]}.log 2>&1
    python3 - $R/$rep-${names[$i]}.json $rep-${names[$i]} <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));g=r['gpu_ms'];p={x['name']:x['gpu_ms'] for x in r['passes']}
sky=p.get('Physical sky and aerial perspective',{}).get('p95',float('nan'));ref=p.get('F13 reflection sample 0',{})
print('%s gpu p50 %.2f p95 %.2f frame p95 %.2f alloc %d | sky p95 %.3f | refl0 p50 %.3f p95 %.3f'%(sys.argv[2],g['p50'],g['p95'],r['frame_ms']['p95'],r['gpu_allocations'],sky,ref.get('p50',0),ref.get('p95',0)))
PY
    echo "  load $(uptime | gsed 's/.*averages: //') top: $(ps -Ao pcpu,comm -r | sed -n 2p | cut -c1-70)"; sleep 20
  done
done
