#!/bin/zsh
# F16 harvest prep, CPU side: normalise each RAW, filter it, drop linked descriptors (RT runs), merge into the script.
# Usage: zsh harvest-process.zsh [--merge]   (without --merge: per-run KEPT files and counts only; the script is untouched)
set -u
cd /Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16 || exit 2
S=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor/1597acae-cc91-42e7-b254-a2edb4a749ce/scratchpad
H=build/f16-harvest/prep
mkdir -p $H/norm $H/kept
BEFORE=$H/pipelines.before.mtl4-json

F_H1=(--constant 28 --function meshlet_tcand_scan --function transparency_clear_rows --function transparency_fullscreen_vs
      --function transparency_resolve_fs --function transparency_composite --function transparency_object --function transparency_mesh
      --function transparency_unlit_fs)
F_H10=(--constant 28 --function opaque_pyramid_level0 --function opaque_pyramid_reduce --function capture_linear_hdr_level)
F_P=(--constant 28 --function particle_update --function particle_compact_scan --function particle_compact_write --function particle_spawn
     --function particle_order_clear --function particle_order_keys --function particle_order_count --function particle_order_scan
     --function particle_order_write --function particle_draw_args --function particle_mesh --function particle_fs
     --function particle_update_depth --function particle_light --function opaque_depth_copy)
F_D=(--constant 29 --function decal_rects --function decal_tile_mask)
F_D8=(--constant 29 --function decal_rows_resolve --function decal_rects --function decal_tile_mask)
F_COV=(--constant 28 --function meshlet_tcand_scan --function transparency_object --function transparency_mesh
       --function opaque_pyramid_level0 --function opaque_pyramid_reduce --function opaque_depth_copy)
typeset -A RT
RT=(h2 1 d2 1 d3 1 d5 1 d7 1 d8 1)

filter_for() {
    case $1 in
        h1) print -r -- ${F_H1[@]} ;;
        h10) print -r -- ${F_H10[@]} ;;
        h11a|h11b) print -r -- ${F_P[@]} ;;
        d8) print -r -- ${F_D8[@]} ;;
        d*) print -r -- ${F_D[@]} ;;
        *) print -r -- ${F_COV[@]} ;;
    esac
}

for raw in $H/raw/*.json; do
    name=${raw:t:r}
    jq -S '.libraries |= map(.path = "@PHOSPHOR_METALLIB@")' $raw > $H/norm/$name.json || { echo "$name NORMALISE FAILED"; continue; }
    libs=$(jq '.libraries|length' $H/norm/$name.json)
    [[ $libs == 1 ]] || { echo "$name STOP libraries=$libs"; continue; }
    filt=(${=$(filter_for $name)})
    python3 -I tools/filter_pipeline_harvest.py $H/norm/$name.json $filt --skip-present $BEFORE --output $H/kept/$name.json > $H/kept/$name.filter.log 2>&1 \
        || { echo "$name FILTER FAILED: $(tail -1 $H/kept/$name.filter.log)"; continue; }
    if [[ -n ${RT[$name]:-} ]]; then
        python3 -I $S/harvest-nolink.py $H/kept/$name.json $H/kept/$name.nolink.json > $H/kept/$name.nolink.log 2>&1 || { echo "$name NOLINK FAILED"; continue; }
        python3 -I tools/filter_pipeline_harvest.py $H/kept/$name.nolink.json $filt --output $H/kept/$name.final.json > $H/kept/$name.refilter.log 2>&1 \
            || { echo "$name REFILTER FAILED: $(tail -1 $H/kept/$name.refilter.log)"; continue; }
    else
        cp $H/kept/$name.json $H/kept/$name.final.json
    fi
    echo "$name kept $(jq -c '.pipeline_descriptors|map_values(length)' $H/kept/$name.final.json) $(cat $H/kept/$name.nolink.log 2>/dev/null)"
done

if [[ ${1:-} == --merge ]]; then
    python3 -I tools/merge_pipeline_harvests.py --output $H/merged.json $BEFORE $H/kept/*.final.json || { echo "MERGE FAILED"; exit 1; }
    jq -S . $H/merged.json > shaders/pipelines.mtl4-json
    echo "merged: $(jq -c '.pipeline_descriptors|map_values(length)' $BEFORE) -> $(jq -c '.pipeline_descriptors|map_values(length)' shaders/pipelines.mtl4-json)"
fi
