#!/bin/zsh
# F16 closure attempt 7, WP HARV: one targeted-harvest round, re-runnable (round 1 = r1; round 2 = r2 after the R7 and EXCL merges).
# Never tools/harvest_pipelines.sh (full re-harvest).
#
# Usage: zsh .scratch/f16/closure-a7/harvest-a7-round.zsh ROUND [options] STAGE...
#   ROUND                    work folder name: build/f16-harvest-a7.noindex/ROUND (r1 has the round-1 defaults below)
#   --bin PATH               the phosphor binary of the frozen tree (default build/release/phosphor); its build folder is the one the
#                            build stage rebuilds and whose generated class plan and archive the process and budget stages read
#   --keys "K1 K2 ..."       tools/f16_keys keys (f16_check --only); required unless ROUND is r1
#   --native-columns C,C     f16_corpus --run columns (r1: legacy,stack,legacy-ovf,legacy-vc,legacy-layers; else none)
#   --apple9-columns C,C     f16_corpus --apple9 columns (r1: legacy,legacy-vc; else none)
#   --scan DIR               an extra folder of existing logs for the scan stage (r1: the attempt-6 output); repeatable
#   --pre-archive FILE       the pre-harvest archive, for the negative stage (default build/f16-harvest-a7.noindex/pre/...)
#   --extra-cmds FILE        JSON [{"name": N, "argv": [...]}, ...]: commands that are no f16_check key (round 2: the R7 hold scenarios, the
#                            scene-load rigs); run archive ON by harvest-a7.py run-cmds into disc/extra/ (UNJUDGED: only key captures and
#                            script keys are judged, tools/run_checked.py:172) and, in the negative stage, on the pre-harvest archive
#   --captures-all           the capture runs of discovery cover EVERY key of the f16_check plan (all captures), not only --keys (the
#                            script keys stay those of --keys); the negative stage keeps the --keys captures
#   --runs-from REGEX        process only the plan runs with a source log matching REGEX (r1 default: the battery capture keys, the
#                            script keys and the attempt-6 logs; the corpus-only legacy runs do not fit row 10's byte budget, see
#                            .scratch/f16/closure-a7/reports/HARV.md); pass '' to process every run
# Stages, in order (each one is idempotent; pass the stages to run):
#   disc     archive-ON discovery on the CURRENT archive: the f16_check plan of the keys, each capture command run alone (harvest-a7.py
#            run-captures, under tools/gpu_lock.py), the script keys through f16_check --run, f16_corpus over the corpus columns
#            (one GPU process at a time: f16_check / f16_corpus take the GPU lock themselves; exit 4 = busy -> retry)
#   scan     harvest-a7.py scan of the discovery folders (+ --scan folders): plan.json + exclusions.txt
#   harvest  harvest-a7.py harvest: every plan command with --harvest-pipelines (under tools/gpu_lock.py)
#   process  harvest-a7.py process --merge --dedup: filter/restrict (class-plan rule)/nolink/canon/merge/dedup into
#            shaders/pipelines.mtl4-json (jq -S); STOP on a failed class-plan check or above row 10's 2876 descriptors
#   build    rebuild phosphor (+ phosphor_tests) under the heavy lock: the archive is regenerated from the script
#   verify   the discovery again on the rebuilt archive into disc-after/ (0 archive misses expected), plus harvest-a7.py verify
#   negative the key captures on the pre-harvest archive (--pre-archive) into disc-neg/: archive misses expected (negative control)
#   budget   row 10: descriptor count and the native archive size; the floor fat archive is a separate step (end of this file)
# Round 2 example:
#   zsh .scratch/f16/closure-a7/harvest-a7-round.zsh r2 --keys "ras-blended-pane transmission-test-rt cost-glass-pane" \
#       disc scan harvest process build verify budget
set -u
# Owner request (2026-12-10): no test window comes to the foreground (every phosphor launch below inherits these SDL3 hints).
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
W=${0:A:h:h:h:h}
cd $W || exit 2
ROUND=${1:?round}; shift
H=$W/build/f16-harvest-a7.noindex/$ROUND
BIN=$W/build/release/phosphor
CORPUS=${HARV_CORPUS:-/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus}
A6=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/f16-final-a6
PRE=$W/build/f16-harvest-a7.noindex/pre/phosphor-archive.pre.metallib
RUNS_FROM=
EXTRA_CMDS=
CAPTURES_ALL=0
UV=(uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy --with pillow python -I)

if [[ $ROUND == r1 ]]; then
    # task items 1-4 (38b2:128, EXCL fog-pane, TESTS lit-textured, G43b vc + legacy) and item 5 (every attempt-6 final-tree miss,
    # mapped to its key: the decal-normal family, the 23.2 lit / vc keys, the decal binned / exact-all / control folders)
    KEYS=(dec-equal-features@unlit decal-features-unlit-temporal
          fog-pane-csm
          lit-textured-tt lit-textured-xf lit-textured-opaque lit-features-alpha1 lit-features-opaque
          vc-unlit-blend vc-unlit-blend/alpha=0.5@ovf
          dec-normal dec-overflow-normal/rig=decal-normal-plane decal-normal-outside decal-normal-plane-async decal-normal-plane-half
          decal-normal-plane-mirrored decal-normal-plane-rtrefl decal-normal-plane-transients decal-normal-resolve
          decal-features-binned decal-features-binned@guides decal-exact-all-guides decal-exact-all-guides@material
          dec-emission-guide dec-emission-ssr dec-texture)
    NATIVE_COLUMNS=legacy,stack,legacy-ovf,legacy-vc,legacy-layers
    APPLE9_COLUMNS=legacy,legacy-vc
    SCANS=($A6)
    RUNS_FROM='/disc/(captures|keys)/|/f16-final-a6/'
else
    KEYS=(); NATIVE_COLUMNS=; APPLE9_COLUMNS=; SCANS=()
fi
STAGES=()
while (( $# )); do
    case $1 in
      --bin)            BIN=${2:A}; shift 2 ;;
      --keys)           KEYS=(${=2}); shift 2 ;;
      --native-columns) NATIVE_COLUMNS=$2; shift 2 ;;
      --apple9-columns) APPLE9_COLUMNS=$2; shift 2 ;;
      --scan)           SCANS+=(${2:A}); shift 2 ;;
      --pre-archive)    PRE=${2:A}; shift 2 ;;
      --runs-from)      RUNS_FROM=$2; shift 2 ;;
      --extra-cmds)     EXTRA_CMDS=${2:A}; shift 2 ;;
      --captures-all)   CAPTURES_ALL=1; shift ;;
      --*)              echo "unknown option $1"; exit 2 ;;
      *)                STAGES+=($1); shift ;;
    esac
done
(( ${#KEYS} )) || { echo "no keys: pass --keys \"K1 K2 ...\""; exit 2; }
[[ -x $BIN ]] || { echo "no binary $BIN"; exit 2; }
BUILD=${BIN:h}
PY=(python3 -I .scratch/f16/closure-a7/harvest-a7.py $ROUND)
mkdir -p $H

retry_busy() {  # exit 4 = GPU busy (the tools take the lock non-blocking): wait and retry
    local rc
    while true; do
        "$@"; rc=$?
        (( rc == 4 )) || return $rc
        echo "  busy (exit 4), retry in 20 s $(date -u +%H:%M:%SZ)"; sleep 20
    done
}

discovery() {  # $1 = output folder, $2 = optional archive FILE (the pre-harvest archive: negative control, capture keys only)
    local out=$1 archive=${2:-} only=() k script=()
    mkdir -p $out
    for k in $KEYS; do only+=(--only $k); done
    # 1. the key plan (no process runs): every capture command of the keys and of the captures they need
    rm -rf $out/keyplan
    python3 -I tools/f16_check.py --binary $BIN --out $out/keyplan $only > $out/keyplan.txt 2>&1 || { echo "key plan failed"; return 1; }
    # 2. the capture keys, one process each (f16_check --run stops at the first capture with an error line; a miss line is one);
    #    --captures-all: the captures of EVERY key (discovery only, never the negative stage)
    local plan=$out/keyplan/plan.json
    if (( CAPTURES_ALL )) && [[ -z $archive ]]; then
        rm -rf $out/keyplan-all
        python3 -I tools/f16_check.py --binary $BIN --out $out/keyplan-all > $out/keyplan-all.txt 2>&1 || { echo "full key plan failed"; return 1; }
        plan=$out/keyplan-all/plan.json
    fi
    ${PY[@]} run-captures $plan $BIN $out/captures ${archive:+--archive} ${archive:+$archive} > $out/captures.log 2>&1
    echo "captures: $(tail -1 $out/captures.log)"
    # 2b. the extra commands (no f16_check key: unjudged runs), archive ON or the pre-harvest archive
    if [[ -n $EXTRA_CMDS ]]; then
        ${PY[@]} run-cmds $EXTRA_CMDS $BIN $out/extra ${archive:+--archive} ${archive:+$archive} > $out/extra.log 2>&1
        echo "extra commands: $(tail -1 $out/extra.log)"
    fi
    [[ -n $archive ]] && return 0
    # 3. the script keys (their backends run every capture and report misses without stopping), through f16_check --run
    script=($(jq -r --argjson keys "$(printf '%s\n' $KEYS | jq -R . | jq -s .)" \
        '.plan | to_entries[] | select(.key as $k | $keys | index($k)) | select(.value.kind == "script") | "--only", .key' $out/keyplan/plan.json))
    if (( ${#script} )) && [[ ! -e $out/keys.done ]]; then
        rm -rf $out/keys
        retry_busy $UV tools/f16_check.py --run --binary $BIN --out $out/keys ${script[@]} > $out/keys.log 2>&1
        echo "f16_check script keys rc=$? ($(( ${#script} / 2 )) keys)"; touch $out/keys.done
    fi
    if [[ -n $NATIVE_COLUMNS && ! -e $out/corpus.done ]]; then
        retry_busy python3 -I tools/f16_corpus.py --run --columns $NATIVE_COLUMNS --corpus $CORPUS --binary $BIN --out $out/corpus \
            --wait-busy-minutes 120 > $out/corpus-native.log 2>&1
        echo "f16_corpus native rc=$?"; touch $out/corpus.done
    fi
    if [[ -n $APPLE9_COLUMNS && ! -e $out/corpus-a9.done ]]; then
        retry_busy python3 -I tools/f16_corpus.py --apple9 --columns $APPLE9_COLUMNS --corpus $CORPUS --binary $BIN --out $out/corpus \
            --wait-busy-minutes 120 > $out/corpus-apple9.log 2>&1
        echo "f16_corpus apple9 rc=$?"; touch $out/corpus-a9.done
    fi
    echo "archive misses (lines) under $out: $(rg -c --no-filename 'Pipeline archive miss' $out -g '*.log' 2>/dev/null | awk '{s+=$1} END {print s+0}')"
}

for stage in $STAGES; do
    echo "== $ROUND $stage $(date -u +%FT%TZ) head $(git rev-parse --short HEAD) bin $BIN"
    case $stage in
      disc)     discovery $H/disc ;;
      scan)     rm -f $H/plan.json $H/exclusions.txt
                kp=(--keys-plan $H/disc/keyplan/plan.json)
                [[ -f $H/disc/keyplan-all/plan.json ]] && kp+=(--keys-plan $H/disc/keyplan-all/plan.json)
                ${PY[@]} scan --tree $W --tree $A6/root $kp $H/disc $SCANS ;;
      harvest)  ${PY[@]} harvest $BIN ;;
      process)  [[ -e $H/pipelines.before.mtl4-json ]] || cp shaders/pipelines.mtl4-json $H/pipelines.before.mtl4-json
                ${PY[@]} process --merge --dedup --class-plan $BUILD/generated/pipeline/material_class_plan.json \
                    ${RUNS_FROM:+--runs-from} ${RUNS_FROM:+$RUNS_FROM} \
                    && ${PY[@]} entries > $H/entries.txt && echo "entries: $H/entries.txt" ;;
      build)    python3 -I tools/heavy_lock.py run --weight 1 --holder harv:build -- cmake --build $BUILD --target phosphor phosphor_tests -j 4 \
                    > $H/build.log 2>&1; echo "build rc=$?" ;;
      verify)   rm -f $H/disc-after/*.done; rm -rf $H/disc-after/captures; discovery $H/disc-after
                ${PY[@]} verify $BIN --tag after ;;
      negative) rm -rf $H/disc-neg; discovery $H/disc-neg $PRE ;;
      budget)   python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive $BUILD/shaders/phosphor-archive.metallib
                jq -c '.pipeline_descriptors|map_values(length)' $H/pipelines.before.mtl4-json shaders/pipelines.mtl4-json ;;
      *) echo "unknown stage $stage"; exit 2 ;;
    esac
done
# Floor fat archive (row 10 last offset < 3.8e9), outside the GPU lane:
#   cmake -S . -B build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release -DPHOSPHOR_ARCHIVE_ARCHS=floor -DPHOSPHOR_SHADER_DEBUG_INFO=OFF
#   python3 -I tools/heavy_lock.py run --weight 1 --holder harv:floor -- cmake --build build/archive-floor --target phosphor_archive -j 8
#   python3 -I tools/f16_archive_metrics.py --fat build/archive-floor/shaders/phosphor-archive.metallib
