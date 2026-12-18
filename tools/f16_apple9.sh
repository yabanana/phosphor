#!/bin/zsh
# F16 01a: the six F15 forced-Apple9 scenarios, native vs apple9, each with --pipeline-sync (no base-pipeline fallback
# frames), fallbackDraws, validation lines and the effective family logged, 8-bit diff native vs apple9.  Same command
# construction as the F15 round-5 helper (tools/f15_check.py capture_command minus capture/report flags) and the same
# validation environment.  With --corpus the 24 corpus-rig captures of tools/f15_corpus.py capture_command run with
# --force-family apple9 --pipeline-sync as well.
#
# usage: f16_apple9.sh BINARY OUTDIR [--corpus CORPUS]
#   NO_SYNC=1 (environment) drops --pipeline-sync (the compile-timing control, docs/F15_HANDOFF.md:307-319).
# Starts GPU processes (one at a time) through tools/gpu_lock.py; run it alone, never inside a timing window.
# Exit: 0 finished (read the log lines: the verdict is the reader's), 2 usage.
ROOT=${0:A:h:h}
CORPUS=""
POS=()
while (( $# )); do
  case $1 in
    --corpus) CORPUS=${2:A}; shift 2 ;;
    *) POS+=($1); shift ;;
  esac
done
(( ${#POS} == 2 )) || { echo "usage: f16_apple9.sh BINARY OUTDIR [--corpus CORPUS]" >&2; exit 2; }
B=${POS[1]:A}; O=${POS[2]:A}
[[ -x $B ]] || { echo "no executable $B" >&2; exit 2; }
[[ -z $CORPUS || -d $CORPUS ]] || { echo "no corpus folder $CORPUS" >&2; exit 2; }
mkdir -p $O
cd $ROOT
L=$O/steps.txt
SYNC=1; [[ ${NO_SYNC:-0} == 1 ]] && SYNC=0
LOCK=(python3 -I $ROOT/tools/gpu_lock.py)
PYM=(uv run --offline --no-project --python 3.13 --with pillow --with numpy python -I)
shasum -a 256 $B | awk '{print substr($1,1,16), $2}' >> $L
echo "$(date +%H:%M:%S) sync=$SYNC" >> $L

# argv of one F15 scenario capture without capture/report/reference flags (one argument per output line)
scenario_args() {
  python3 -I - $ROOT $B $1 $O/x $SYNC <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1] + "/tools")
import f15_check as f
command = [str(x) for x in f.capture_command(pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4]))]
drop = {"--capture-linear": 1, "--capture-linear-frame": 1, "--capture-linear-accumulate": 1, "--capture-linear-signal": 1,
        "--export-reference": 1, "--export-reference-frame": 1, "--report": 1, "--debug-lighting": 1}
out, i = [], 1
while i < len(command):
    if command[i] in drop:
        i += 1 + drop[command[i]]
        continue
    out.append(command[i])
    i += 1
if sys.argv[5] == "1":
    if "--pipeline-sync" not in out:
        out.append("--pipeline-sync")
else:
    out = [a for a in out if a != "--pipeline-sync"]
print("\n".join(out))
PY
}

# argv of one corpus-rig capture (one argument per output line)
corpus_args() {
  python3 -I - $ROOT $B $CORPUS $1 $O/corpus/$1 $SYNC <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1] + "/tools")
import f15_corpus as c
command = [str(x) for x in c.capture_command(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4], pathlib.Path(sys.argv[5]))]
if sys.argv[6] != "1":
    command = [a for a in command if a != "--pipeline-sync"]
print("\n".join(command[1:]))
PY
}

for k in combo-all-lobes-sun subsurface-volumetric-sun layers-patch transmission-glass-behind-glass transmissive-shadow-pane-sun@rt texture-coat-sun; do
  args=("${(@f)$(scenario_args $k)}")
  sv=1; [[ " ${args[*]} " == *" --rt on "* ]] && sv=0
  for fam in native apple9; do
    extra=(); [[ $fam == apple9 ]] && extra=(--force-family apple9)
    # F16 closure decision D1: a shader-validated run passes --no-pipeline-archive (the app disables the archive under shader
    # validation anyway: the letter of the rule, no change of behaviour); --pipeline-sync comes from scenario_args.
    if [[ $sv == 1 ]]; then envs=(MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1); svargs=(--no-pipeline-archive); else envs=(MTL_DEBUG_LAYER=1); svargs=(); fi
    $LOCK env $envs $B "${args[@]}" "${extra[@]}" $svargs --frames 64 --report $O/$k-$fam.json --capture $O/$k-$fam.png > $O/$k-$fam.log 2>&1
    rc=$?
    # F16.46 23.1 (attempt 7b): the renderer command line beside its log (tools/f16_battery.py _o7_status_commands)
    python3 -I -c 'import json, sys; open(sys.argv[1], "w").write(json.dumps({"command": sys.argv[4:], "returncode": int(sys.argv[2]), "env": dict(e.split("=", 1) for e in sys.argv[3].split())}) + "\n")' \
      $O/$k-$fam.log.status.json $rc "${(j: :)envs}" $B "${args[@]}" "${extra[@]}" $svargs --frames 64 --report $O/$k-$fam.json --capture $O/$k-$fam.png
    echo "$(date +%H:%M:%S) $k $fam (sv=$sv) exit $rc fallbackDraws $(jq '.pipelines.measured.fallbackDraws' $O/$k-$fam.json) validation $(grep -ci 'validation error\|failed assertion' $O/$k-$fam.log) effective $(jq -r '.hardware.effective_capabilities // empty' $O/$k-$fam.json | head -c 40)" | tee -a $L
  done
  $PYM - $O/$k-native.png $O/$k-apple9.png $SYNC <<'PY' | tee -a $L
import sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1])).astype(int)
b = np.asarray(Image.open(sys.argv[2])).astype(int)
d = np.abs(a - b)[..., :3].max(axis=2)
print(f"  {sys.argv[1].split('/')[-1][:-11]} native vs apple9 (pipeline-sync {sys.argv[3]}):{int((d > 0).sum())} px differ, max delta {int(d.max())}")
PY
done

if [[ -n $CORPUS ]]; then
  names=("${(@f)$(python3 -I - $ROOT <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/tools")
import f15_corpus as c
print("\n".join(sorted(c.MODELS)))
PY
)}")
  for k in $names; do
    mkdir -p $O/corpus/$k
    cargs=("${(@f)$(corpus_args $k)}")
    $LOCK env MTL_DEBUG_LAYER=1 $B "${cargs[@]}" --force-family apple9 > $O/corpus/$k/log.txt 2>&1
    rc=$?
    echo "$(date +%H:%M:%S) corpus $k apple9 exit $rc fallbackDraws $(jq '.pipelines.measured.fallbackDraws' $O/corpus/$k/report.json 2>/dev/null) validation $(grep -ci 'validation error\|failed assertion' $O/corpus/$k/log.txt)" | tee -a $L
  done
fi
echo "$(date +%H:%M:%S) done" >> $L
exit 0
