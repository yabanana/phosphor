#!/bin/zsh
# G43b review item 5: the GPU cost of decision C (and of review item 1) on the transparency pass.  Timing only: run it in a quiet
# timing window, never under load.  Correctness of the scenes is checked elsewhere (G43.md); this script measures and judges nothing
# beyond f16_band's own validity rules.
#
# What changed per transparent fragment:
#   - legacy lighting (the CLI default), decision C (1eb7403f): the coverage alpha is visibility_alpha_fs's expression, a second
#     base-colour fetch (implicit LOD + bias(mipBias)) next to shadeSurface's own fetch; plus layerCoverage<LayerAlphaGrad>, which
#     evaluates the layer stack a second time for a MASK stack (alphaCutoff > 0: raster transport, MASK + transmission) and returns 1
#     at once for a BLEND stack (layer_resolve.h:198, the same condition shadeSurface uses: material_shading.h:766).
#   - lighting receivers, review item 1 (9ec8a3d7): the lit coverage is computed by the helper too (the explicit gradient fetch and
#     the LayerAlphaGrad stack factor), so the lit fragments now pay the same second fetch.
#
# Usage: zsh .scratch/f16/closure-a7/g43b-costs.sh PRE C FINAL OUT ["SCENE ..."]
#   PRE   = a phosphor built at 7f279879 (rebased on 5d483111, the state before decision C: every transparency fragment blends with
#           shadeSurface's alpha), C = one built at d9b87983 (decision C, before the review fixes), FINAL = one built at the G43b head.
#   Bundles without phosphor-archive.metallib (legacy lighting is not harvested: with an archive the legacy runs log archive misses,
#   which f16_band refuses), each with shaders/phosphor.metallib and shaders/graph-plans.json next to the binary.
#   Scenes (default: all five): tex-blend-grid tex-blend-cc stack-blend stack-mask-raster tex-blend-grid-lit
#     tex-blend-grid      procedural lit-textured-alpha1 (the grid of textured BLEND spheres, alpha 1), legacy lighting
#     tex-blend-cc        ClearCoatTest (gate 43's model; Partial_Coating = PartialCoating_Alpha.png BLEND), legacy lighting
#     stack-blend         ClearCoatTest with Partial_Coating as a BLEND layer stack (RoughnessStripes mask), legacy lighting
#     stack-mask-raster   TransmissionTest with GreenMask as a MASK layer stack (gate 43's stack override), --transmission raster,
#                         legacy lighting: the double stack evaluation
#     tex-blend-grid-lit  tex-blend-grid with a lighting receiver (--rt on --shadows rt): review item 1's second fetch
# Each scene is one tools/f16_band.py window: arms pre (A), aa (A/A copy of pre), c and final; 5 replicas, order reversed every
# replica, 20 s rest, one quiet-gate window; the Transparency pass's p50 (--pass Transparency: the fragments that changed run there;
# the frame row is left out because its A/A noise rule, limit / 3 = 0.033 ms, would void most windows);
# no budget exists for this row (band 0.10 ms, so exit 0 and 1 both mean "valid, measured": read the deltas).
# Run it as: python3 -I tools/heavy_lock.py run --weight 2 --holder gpu:timing -- zsh .scratch/f16/closure-a7/g43b-costs.sh ...
# (under weight 2 f16_band takes no GPU lock of its own).  Exit: 0 every window valid, 6 an invalid run, 7 a void window,
# 75 no quiet window, 2 usage.  G43B_MODE=plan prints every command (f16_band plan --commands) and runs nothing.
# G43B_MODE=load (review item 4, the r7-load-timing method): scene-load wall clock of ClearCoatTest with a transformed MASK twin
# (Partial_Coating's base colour through a KHR_texture_transform: the scene loads the _tt alpha twin), C against FINAL (FINAL waits for
# the twin at load, C requested it on first use); the engine's STARTUP line "first frame submitted X ms after launch | startup
# pipelines Y ms" and FINAL's "ALPHA-PREWARM ... wait Z ms"; one discarded warm-up run per binary, then 3 runs each, alternating.
# Warm Metal compiler cache only (a cold cache needs system changes).
set -u
MODE=${G43B_MODE:-run}
(( $# >= 4 )) || { print -r -- "usage: g43b-costs.sh PRE C FINAL OUT [\"SCENE ...\"]"; exit 2 }
PRE=$1 C=$2 FINAL=$3 OUT=$4
K=${G43B_CORPUS:-/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus}
REPO=${0:A:h:h:h:h}
for b in $PRE $C $FINAL; do [[ -x $b && -f ${b:h}/shaders/phosphor.metallib ]] || { print -r -- "not a bundle: $b"; exit 2 }; done
for b in $PRE $C $FINAL; do [[ ! -e ${b:h}/shaders/phosphor-archive.metallib ]] || { print -r -- "bundle carries an archive: $b"; exit 2 }; done
mkdir -p $OUT/overrides || exit 2
CC=$K/ClearCoatTest/glTF
print -r -- '{"schema": "phosphor-material-overrides", "version": 2, "overrides": [{"name": "Partial_Coating", "layers": {"mask": {"path": "'$CC'/RoughnessStripes.png"}, "layers": [{"material": "Simple_Coating", "maskChannel": "R"}, {"material": "Partial_Base", "maskChannel": "A"}]}}]}' > $OUT/overrides/stack-blend.json
print -r -- '{"schema": "phosphor-material-overrides", "version": 2, "overrides": [{"name": "GreenMask", "base": {"alphaMode": "mask", "alphaCutoff": 0.13, "baseColorTexture": null, "baseColor": [0.1499594897031784, 0.83077073097229, 0.19120188057422638, 1.0]}, "layers": {"mask": {"path": "'$CC'/RoughnessStripes.png"}, "layers": [{"material": "YellowTrans", "maskChannel": "G"}, {"material": "YellowTransRough", "maskChannel": "B"}]}}, {"name": "YellowTransRough", "base": {"baseColor": [0.8468738198280334, 0.8713662624359131, 0.09305903315544128, 0.0]}}]}' > $OUT/overrides/stack-mask-raster.json
COMMON=(--render-path visibility --geometry-path mesh --gi off --reflections off --ao off --lighting legacy --lighting-denoise off
        --atmosphere off --fog off --clouds off --post --tonemap aces --upscaler native --resolution 1920x1080 --frames 256 --warmup 384
        --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync --transparency on)
LEGACY=(--rt off --shadows off)
RECEIVER=(--rt on --shadows rt)
typeset -A SCENES
SCENES[tex-blend-grid]="--scene procedural --bench 2 --material-scenario lit-textured-alpha1 ${LEGACY[*]}"
SCENES[tex-blend-cc]="--bench 4 --scene $CC/ClearCoatTest.gltf --corpus-rig 0,0 ${LEGACY[*]}"
SCENES[stack-blend]="--bench 4 --scene $CC/ClearCoatTest.gltf --corpus-rig 0,0 --material-overrides $OUT/overrides/stack-blend.json ${LEGACY[*]}"
SCENES[stack-mask-raster]="--bench 4 --scene $K/TransmissionTest/glTF/TransmissionTest.gltf --corpus-rig 0,0 --transmission raster --material-overrides $OUT/overrides/stack-mask-raster.json ${LEGACY[*]}"
SCENES[tex-blend-grid-lit]="--scene procedural --bench 2 --material-scenario lit-textured-alpha1 ${RECEIVER[*]}"
if [[ $MODE == load ]]; then
  print -r -- '{"schema": "phosphor-material-overrides", "version": 2, "overrides": [{"name": "Partial_Coating", "base": {"alphaMode": "mask", "alphaCutoff": 5.960464477539063e-08, "metallicRoughnessTexture": {"path": "'$CC'/PartialCoating.png"}, "baseColorTexture": {"path": "'$CC'/PartialCoating_Alpha.png", "transform": {"offset": [0.25, 0.1], "rotation": 0.5, "scale": [1.5, 0.75]}}}}]}' > $OUT/overrides/tt-mask.json
  LOAD=(--bench 4 --scene $CC/ClearCoatTest.gltf --corpus-rig 0,0 --material-overrides $OUT/overrides/tt-mask.json --transparency off
        --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off
        --lighting-denoise off --post --upscaler native --resolution 1920x1080 --frames 8 --warmup 0 --fixed-timestep --offscreen --no-ui
        --no-vsync)
  print -r -- "g43b load timing $(date '+%F %T') | c $(shasum -a 256 $C | cut -c1-8) final $(shasum -a 256 $FINAL | cut -c1-8) | load avg $(sysctl -n vm.loadavg)" | tee -a $OUT/load.txt
  for run in warm-up 1 2 3; do
    for tag in c final; do
      bin=$FINAL; [[ $tag == c ]] && bin=$C
      text=$($bin $LOAD 2>&1)
      line=$(print -r -- $text | rg -o 'STARTUP first frame submitted [0-9.]+ ms after launch \| startup pipelines [0-9.]+ ms' | tail -1)
      prewarm=$(print -r -- $text | rg -o 'ALPHA-PREWARM [^\n]*' | tail -1)
      print -r -- "tt-mask $tag $run: ${line#STARTUP } ${prewarm:+| $prewarm}" | tee -a $OUT/load.txt
    done
  done
  print -r -- "load avg after $(sysctl -n vm.loadavg)" | tee -a $OUT/load.txt
  exit 0
fi
print -r -- "g43b costs $(date '+%F %T') | pre $(shasum -a 256 $PRE | cut -c1-8) c $(shasum -a 256 $C | cut -c1-8) final $(shasum -a 256 $FINAL | cut -c1-8) | load avg $(sysctl -n vm.loadavg)" | tee -a $OUT/summary.txt
worst=0
for scene in ${=5:-tex-blend-grid tex-blend-cc stack-blend stack-mask-raster tex-blend-grid-lit}; do
  [[ -n ${SCENES[$scene]:-} ]] || { print -r -- "unknown scene $scene"; exit 2 }
  mkdir -p $OUT/$scene || exit 2
  print -l -- ${=SCENES[$scene]} $COMMON > $OUT/$scene/scene-args.txt
  if [[ $MODE == plan ]]; then
    python3 -I $REPO/tools/f16_band.py plan --scene-args $OUT/$scene/scene-args.txt --arm pre=$PRE --arm aa=$PRE --arm c=$C \
        --arm final=$FINAL --rest 20 --commands || exit 2
    continue
  fi
  python3 -I $REPO/tools/f16_band.py run --out $OUT/$scene/band --scene-args $OUT/$scene/scene-args.txt \
      --arm pre=$PRE --arm aa=$PRE --arm c=$C --arm final=$FINAL --aa aa --statistic p50 --pass Transparency \
      --rest 20 > $OUT/$scene/band.log 2>&1
  code=$?
  print -r -- "$scene f16_band exit $code" | tee -a $OUT/summary.txt
  grep -E "^(arms:|invalid|result:|no quiet)|median delta|A\/A |verdict|\\(p50\\):" $OUT/$scene/band.log | tee -a $OUT/summary.txt
  case $code in
    0|1) ;;
    *) (( code > worst )) && worst=$code ;;
  esac
done
print -r -- "load avg after $(sysctl -n vm.loadavg)" | tee -a $OUT/summary.txt
exit $worst
