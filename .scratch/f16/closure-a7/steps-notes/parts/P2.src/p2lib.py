"""Shell snippets of the P2 fragment (battery closure round, attempt 7).

Every snippet is a zsh -c string.  The battery driver expands EVERY `{...}` group of an argv word (tools/f16_battery.py TOKEN), so the
snippets contain no brace except real placeholders: no ${var}, no awk actions, no jq objects, no `{ ...; }` groups (use `if ...; fi`,
`$var:r`, `$var:t`, `$#array`).
"""

VALIDATE_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog",
                "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}
API_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog"}   # a run without --pipeline-sync: API layer only (decision D1 as merged)
REJECT_VALIDATION = ["Validation Error", "Invalid Metal usage", "GPU feedback failure", "GPU timeout", "command buffers failed", "^\\[ERROR\\]"]

SPONZA = "S=$(git worktree list --porcelain | sed -n '1s/^worktree //p')/assets/sponza/Sponza.gltf; "

PYR_FIXTURE = ("--scene procedural --bench 2 --material-scenario pyr-checker --render-path visibility --geometry-path mesh --rt off --shadows off "
               "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720")
PYR_TAIL = "--warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen"

DEPTH_FIXTURE = ('--scene "$S" --bench 4 --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off '
                 "--reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720")

# The Sponza D2 command of tools/f16_exact.sh at the 8-frame, 1080p size of the absence rig (tools/f16_absence.py `sponza-d2-short`).
D2_SHORT = ('--scene "$S" --bench 4 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 '
            "--gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on --clouds on --post --upscaler native "
            "--temporal-script --fixed-timestep --offscreen --no-ui --no-vsync --resolution 1920x1080 --frames 8 --warmup 0 --gpu-timing-serial "
            "--day-length 64")

PYRAMID_LABEL = 'shape=box, label="Opaque colour pyramid\\n'
DEPTH_LABEL = 'shape=box, label="Opaque depth copy\\n'
DEPTH_CHECK_LABEL = 'shape=box, label="Opaque depth copy check\\n'
STEP_LABEL = 'shape=box, label="Particle step\\n'

# compile rows after frame 0 of a frame-trace CSV (src/diagnostics/frame_trace.h: flags bit 2 = FrameGraphCompile), space separated
COMPILE_ROWS = ("$(grep '^frame,' @TRACE@ | cut -d, -f2,4 | while IFS=, read -r i f; do if (( i > 0 && (f & 4) )); then print -r -- $i; fi; done"
                " | tr '\\n' ' ' | sed 's/ *$//')")


def gpu_run(argv_text, log_name="engine.log"):
    """`setopt pipefail; <command> 2>&1 | tee {STEP}/<log>`: the renderer's exit status survives the tee."""
    return "setopt pipefail; " + argv_text + " 2>&1 | tee {STEP}/" + log_name


def sponza_gpu_run(argv_text, log_name="engine.log"):
    return SPONZA + gpu_run(argv_text, log_name)


def presence_judge(run_id, first_id, ctl_id, prefix, label, name):
    """The CPU judge of a presence run (23:169 pyramid, 23b:136 (a) depth copy): see the procedure paragraph of each box."""
    s = ("R={STEP of 18.@RUN@}; F={STEP of 18.@FIRST@}; K={STEP of 18.@CTL@}\n"
         "L='@LABEL@'\n"
         "bad=0\n"
         "D=$(jq -r '.transparency.@P@_deferred_frames_total' $R/report.json)\n"
         "N=$(jq -r '.frames' $R/report.json)\n"
         "B=$(jq -r '.transparency.@P@_bytes' $R/report.json)\n"
         "X=@RX@\n"
         'print -r -- "run: frames $N deferred $D bytes $B compile rows after frame 0: [$X]"\n'
         'if ! (( D > 0 && D < N )); then bad=1; print -r -- "FAIL run: @NAME@ deferred frames not in 1..frames-1"; fi\n'
         'if [[ $X != $D ]]; then bad=1; print -r -- "FAIL run: expected exactly one FrameGraphCompile after frame 0, at frame $D"; fi\n'
         'if ! (( B > 0 )); then bad=1; print -r -- "FAIL run: @P@_bytes is not positive"; fi\n'
         'if ! grep -Fq -- $L $R/final.dot; then bad=1; print -r -- "FAIL run: the final graph has no @NAME@ node"; fi\n'
         "FD=$(jq -r '.transparency.@P@_deferred_frames_total' $F/report.json)\n"
         'print -r -- "first frame: deferred $FD"\n'
         'if grep -Fq -- $L $F/first.dot; then bad=1; print -r -- "FAIL first: the graph of the first frame already has the @NAME@ node"; fi\n'
         'if ! (( FD >= 1 )); then bad=1; print -r -- "FAIL first: no deferred frame on a one-frame run"; fi\n'
         "KD=$(jq -r '.transparency.@P@_deferred_frames_total' $K/report.json)\n"
         "KX=@KX@\n"
         'print -r -- "control (--pipeline-sync): deferred $KD compile rows after frame 0: [$KX]"\n'
         'if [[ $KD != 0 ]]; then bad=1; print -r -- "FAIL control: deferred frames are not 0 with --pipeline-sync"; fi\n'
         'if [[ -n $KX ]]; then bad=1; print -r -- "FAIL control: an extra FrameGraphCompile with --pipeline-sync"; fi\n'
         'if ! grep -Fq -- $L $K/final.dot; then bad=1; print -r -- "FAIL control: the final graph has no @NAME@ node"; fi\n')
    s = s.replace("@RX@", COMPILE_ROWS.replace("@TRACE@", "$R/trace.csv")).replace("@KX@", COMPILE_ROWS.replace("@TRACE@", "$K/trace.csv"))
    s = s.replace("@RUN@", run_id).replace("@FIRST@", first_id).replace("@CTL@", ctl_id).replace("@P@", prefix).replace("@LABEL@", label)
    s = s.replace("@NAME@", name)
    return s


PRESENCE_TAIL = ('if (( bad )); then print -r -- "PRESENCE-FAIL"; exit 1; fi\n'
                 'print -r -- "PRESENCE-OK @NAME@: deferred $D of $N frames, one FrameGraphCompile at frame $X, none with --pipeline-sync"\n')

DEPTH_CHECK_PART = (
    "G={STEP of 18.@CHECKRUN@}\n"
    "CD=$(jq -r '.transparency.opaque_depth_deferred_frames_total' $G/report.json)\n"
    "T=$(grep -c '^DEPTHCOPY frame ' $G/engine.log)\n"
    "P=$(grep -c '^DEPTHCOPY frame [0-9]* | texels [0-9]* x [0-9]* | mismatches 0 | PASS$' $G/engine.log)\n"
    "A=$(grep -c '^DEPTHCOPY frame [0-9]* | absent$' $G/engine.log)\n"
    "FAILS=$(grep -c '^DEPTHCOPY.*FAIL' $G/engine.log)\n"
    "CF=$(jq -r '.frames' $G/report.json)\n"
    'print -r -- "check frames: frames $CF deferred $CD DEPTHCOPY lines $T pass $P absent $A fail $FAILS"\n'
    'if (( T != CF / 4 )); then bad=1; print -r -- "FAIL check run: expected one DEPTHCOPY line per check frame (frames/4)"; fi\n'
    'if (( T != P + A )); then bad=1; print -r -- "FAIL check run: a DEPTHCOPY line is neither PASS nor absent"; fi\n'
    'if (( FAILS != 0 || P < 1 )); then bad=1; print -r -- "FAIL check run: a DEPTHCOPY FAIL or no PASS at all"; fi\n'
    'if (( A != CD / 4 )); then bad=1; print -r -- "FAIL check run: absent lines are not the check frames before the copy exists (deferred / 4)"; fi\n'
    "NC=$(grep -c 'shape=box, label=\"Opaque depth copy check' $G/final.dot)\n"
    'print -r -- "check pass nodes in the last graph: $NC"\n')


def absence_sweep(bytes_field, labels, what):
    """The CPU judge of an absence sweep over the row-18 absence rigs and the F13 / F14 subset (23:174 pyramid, 23b:132 depth copy)."""
    lines = [
        "C={CHECK}; S={STEP of 9.22b.c3}",
        "bad=0; n=0",
        "for j in $C/absence/*-new.json(N) $C/absence@exact/*-new.json(N) $C/absence@f15-sun/*-new.json(N) $C/absence@f15-rt/*-new.json(N); do",
        "  d=$j:r.dot; b=$(print -r -- $j | sed 's/-new[.]json$/-base.json/')",
        "  if [[ ! -f $d || ! -f $b ]]; then print -r -- \"MISSING $d or $b\"; exit 2; fi",
        "  n=$((n + 1)); x=$(jq -r '.transparency.@BYTES@' $j); k=0",
    ]
    for label in labels:
        lines.append("  k=$((k + $(grep -Fc -- '" + label + "' $d)))")
    lines += [
        "  r1=$(jq -r '.pipelines.requests' $j); r0=$(jq -r '.pipelines.requests' $b)",
        "  print -r -- \"$j:h:t/$j:t @BYTES@ $x pass_nodes $k requests $r1/$r0\"",
        "  if [[ $x != 0 || $k != 0 || $r1 != $r0 ]]; then bad=1; fi",
        "done",
        "m=0",
        "for j in $S/*/renderer.json(N); do",
        "  m=$((m + 1)); x=$(jq -r '.transparency.@BYTES@' $j)",
        "  print -r -- \"f13-f14 $j:h:t @BYTES@ $x\"",
        "  if [[ $x != 0 ]]; then bad=1; fi",
        "done",
        "if (( n != 10 || m != 5 || bad )); then print -r -- \"ABSENCE-FAIL @WHAT@ rig cases $n of 10, f13-f14 cases $m of 5, violations $bad\"; exit 1; fi",
        "print -r -- \"ABSENCE-OK @WHAT@: $n rig cases and $m F13/F14 cases, bytes 0, no pass node, equal PIPELINES requests\"",
    ]
    return "\n".join(lines).replace("@BYTES@", bytes_field).replace("@WHAT@", what) + "\n"


def absence_flagged(bytes_field, labels, what, ctl_id):
    """The same per-case predicate on the flagged Sponza control: it must FAIL (exit 1) because the pass is present."""
    lines = [
        "K={STEP of 18.@CTL@}",
        "j=$K/flagged.json; d=$K/flagged.dot",
        "x=$(jq -r '.transparency.@BYTES@' $j); k=0",
    ]
    for label in labels:
        lines.append("k=$((k + $(grep -Fc -- '" + label + "' $d)))")
    lines += [
        "print -r -- \"flagged Sponza D2: @BYTES@ $x pass_nodes $k\"",
        "if [[ $x == null || -z $k ]]; then print -r -- \"INVALID flagged control\"; exit 2; fi",
        "if [[ $x != 0 || $k != 0 ]]; then print -r -- \"ABSENCE-FAIL @WHAT@ (the check can fail): the flagged run has the pass\"; exit 1; fi",
        "print -r -- \"ABSENCE-OK @WHAT@ on the flagged run: the absence check cannot fail\"",
    ]
    return ("\n".join(lines) + "\n").replace("@BYTES@", bytes_field).replace("@WHAT@", what).replace("@CTL@", ctl_id)


LEVELS_JUDGE = (
    "C={CHECK}/pyr-checker@levels\n"
    "bad=0\n"
    "if ! jq -e '.exit == 0 and .reason == \"\" and ([.arms[].runs[].returncode] | all(. == 0)) and (.identity | to_entries | all(.value.equal))' $C/summary.json > /dev/null; then\n"
    "  bad=1; print -r -- \"FAIL summary.json: exit, reason, run return codes or the repeat identity\"\n"
    "fi\n"
    "if ! jq -e '.controls.box == 1 and .exit == 0' $C/script-result.json > /dev/null; then bad=1; print -r -- \"FAIL script-result.json: the box control must fail (1)\"; fi\n"
    "for a in 1280x720 1920x1080; do\n"
    "  W=$(print -r -- $a | cut -dx -f1); H=$(print -r -- $a | cut -dx -f2); sizes=''\n"
    "  for l in 0 1 2 3 4 5 6 7 8 9 10; do\n"
    "    ew=$((W >> l)); eh=$((H >> l))\n"
    "    if (( ew < 1 )); then ew=1; fi\n"
    "    if (( eh < 1 )); then eh=1; fi\n"
    "    got=$(head -n 2 $C/$a/level$l.pfm | tail -n 1)\n"
    "    sizes=\"$sizes $got\"\n"
    "    if [[ $got != \"$ew $eh\" ]]; then bad=1; print -r -- \"FAIL $a level$l: header '$got', expected '$ew $eh'\"; fi\n"
    "  done\n"
    "  print -r -- \"$a levels:$sizes\"\n"
    "  if [[ -f $C/$a/level11.pfm ]]; then bad=1; print -r -- \"FAIL $a: a level 11 exists\"; fi\n"
    "done\n"
    "if (( bad )); then print -r -- \"LEVELS-FAIL\"; exit 1; fi\n"
    "print -r -- \"LEVELS-OK 11 levels at their own size on both arms\"\n")

HDR_CASES = "cornell-clustered-ssr cornell-restir grid-sky manylights-restir sponza-d2"
HDR_CMP = (
    "K={STEP of 18.@HDR@}; Z={ROOT}/build/f16-baseline/exact\n"
    "bad=0\n"
    "for c in " + HDR_CASES + "; do\n"
    "  if cmp -s $K/$c.pfm $Z/$c.pfm; then print -r -- \"$c: byte-identical to the 01b baseline\"; else bad=1; print -r -- \"FAIL $c: differs from (or is missing next to) the 01b baseline\"; fi\n"
    "done\n"
    "if (( bad )); then print -r -- \"HDR-FAIL\"; exit 1; fi\n"
    "print -r -- \"HDR-OK 5 captures byte-identical with --debug-opaque-pyramid\"\n")


def table_judge(step_id, keys, what):
    """The published per-object table of an F15 raster run: the scenario headings and the worst / pooled lines of summary.md are printed."""
    lines = ["S={STEP of @ID@}", "bad=0"]
    for key in keys:
        lines.append("if ! grep -q '^## " + key + " ' $S/summary.md; then bad=1; print -r -- \"FAIL no section " + key + "\"; fi")
    lines += [
        "n=$(grep -c '^worst object mean' $S/summary.md)",
        "p=$(grep -c '^pooled glass mask' $S/summary.md)",
        "o=$(grep -Ec '^[|] (thin|volume) ' $S/summary.md)",
        "grep -E '^## |^pooled glass mask|^worst object mean|^[|] (thin|volume) ' $S/summary.md",
        "if (( n != @N@ || p != @N@ || o < @N@ )); then bad=1; print -r -- \"FAIL worst lines $n, pooled lines $p, object rows $o\"; fi",
        "print -r -- \"summary heading: $(head -n 1 $S/summary.md)\"",
        "if (( bad )); then print -r -- \"TABLE-FAIL @WHAT@\"; exit 1; fi",
        "print -r -- \"TABLE-OK @WHAT@: $n scenarios, $o per-object rows (mean and p95 above)\"",
    ]
    return ("\n".join(lines) + "\n").replace("@ID@", step_id).replace("@N@", str(len(keys))).replace("@WHAT@", what)


S3_SCRIPT = (
    "uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy --with pillow python -I tools/f16_raster_reference.py selftest --only S3"
    " | tee {STEP}/s3.txt\n")

HELD_JUDGE = (
    "R={STEP of 18.@LATE@}/particles-pool-late@async-compile/report.json\n"
    "jq -r '.particles | \"frames \\(.steps_total) steps, first step frame \\(.first_step_frame), deferred \\(.deferred_frames_total), alive \\(.alive_last), spawned \\(.spawned_total), dropped \\(.dropped_total)\"' $R\n"
    "jq -e '.particles.effective == true and .particles.deferred_frames_total > 0 and .particles.first_step_frame == 120 + .particles.deferred_frames_total "
    "and .particles.steps_total == 600 - .particles.first_step_frame and .gpu_allocations == 0 and .pipelines.measured.fallbackDraws == 0' $R > /dev/null\n"
    "code=$?\n"
    "if (( code != 0 )); then print -r -- \"HELD-FAIL\"; exit 1; fi\n"
    "print -r -- \"HELD-OK every frame from the emitters' frame is either held (no step) or steps: first step frame = 120 + deferred, steps = 600 - first step frame\"\n")

CREATION_JUDGE = (
    "K={STEP of 18.@CREATION@}\n"
    "bad=0\n"
    "if grep -Fq -- '" + STEP_LABEL + "' $K/creation.dot; then bad=1; print -r -- \"FAIL creation frame: the graph already has a Particle step node\"; fi\n"
    "if ! jq -e '.particles.deferred_frames_total >= 1 and .particles.steps_total == 0 and .particles.spawned_total == 0' $K/report.json > /dev/null; then bad=1; print -r -- \"FAIL creation frame: expected deferred >= 1, steps 0, spawned 0\"; fi\n"
    "jq -c '[.frames, .particles.deferred_frames_total, .particles.steps_total, .particles.spawned_total]' $K/report.json\n"
    "if (( bad )); then print -r -- \"CREATION-FAIL\"; exit 1; fi\n"
    "print -r -- \"CREATION-OK the creation frame (frame 120) is held: no Particle step node, no step, nothing spawned\"\n")

PAUSE_JUDGE = (
    "C={CHECK}; D=$C/particles-pool-pause/dump; P=$C/particles-pool/dump; J=$C/particles-pool-pause/summary.json\n"
    "bad=0\n"
    "if ! jq -e '.exit == 0 and .reason == \"\" and .summary_line == true and .steps_total == 600 and .threshold_ulp == 0 and (.check_frames | length) == 630 "
    "and (.failed_fields | length) == 630 and (.failed_fields | all(length == 0)) and (.dumps_compared | length) == 32 and (.dumps_compared | index(\"pool-629.bin\")) != null' $J > /dev/null; then\n"
    "  bad=1; print -r -- \"FAIL summary.json: PASS on every one of the 630 frames, 32 dumps compared\"\n"
    "fi\n"
    "for n in $(seq 400 429); do\n"
    "  if ! cmp -s $D/pool-399.bin $D/pool-$n.bin; then bad=1; print -r -- \"FAIL pool-$n.bin differs from pool-399.bin\"; fi\n"
    "done\n"
    "for n in $(seq 399 429); do\n"
    "  if ! grep -q '\"step\": 400,' $D/pool-$n.json; then bad=1; print -r -- \"FAIL pool-$n.json is not step 400\"; fi\n"
    "done\n"
    "if ! cmp -s $D/pool-629.bin $P/pool-599.bin; then bad=1; print -r -- \"FAIL pool-629.bin differs from the un-paused particles-pool pool-599.bin\"; fi\n"
    "if (( bad )); then print -r -- \"PAUSE-FAIL\"; exit 1; fi\n"
    "print -r -- \"PAUSE-OK 630 check frames PASS, pool-399..429 byte-identical at step 400 (31 files), pool-629 = un-paused pool-599\"\n")

STILL_JUDGE = (
    "C={CHECK}; D=$C/particles-pool-orbit@still/dump; J=$C/particles-pool-orbit@still/summary.json\n"
    "bad=0\n"
    "if ! jq -e '.exit == 0 and .reason == \"\" and .summary_line == true and (.failed_fields | length) == 0 and (.check_frames | length) == 63' $J > /dev/null; then\n"
    "  bad=1; print -r -- \"FAIL summary.json: exit 0, no failed field, 63 check frames\"\n"
    "fi\n"
    "for s in order pool; do\n"
    "  for f in 419 429; do\n"
    "    if ! cmp -s $D/$s-409.bin $D/$s-$f.bin; then bad=1; print -r -- \"FAIL $s-$f.bin differs from $s-409.bin\"; fi\n"
    "  done\n"
    "done\n"
    "if [[ ! -s $D/order-409.bin ]]; then bad=1; print -r -- \"FAIL order-409.bin is missing or empty\"; fi\n"
    "if (( bad )); then print -r -- \"STILL-FAIL\"; exit 1; fi\n"
    "print -r -- \"STILL-OK three consecutive check frames 409 / 419 / 429 of the held camera: order and pool lists byte-identical\"\n")

REST_JUDGE = (
    "C={CHECK}/particles-bounce; H={ROOT}/src/renderer/gpu_types.h\n"
    "T=$(sed -n 's/^.*PARTICLE_REST_TOLERANCE = \\([0-9.eE+-]*\\)f;.*$/\\1/p' $H)\n"
    "print -r -- \"kRestTolerance (PARTICLE_REST_TOLERANCE) $T m\"\n"
    "if [[ -z $T ]]; then print -r -- \"REST-FAIL no PARTICLE_REST_TOLERANCE in gpu_types.h\"; exit 2; fi\n"
    "jq -c '[.min_y_m, .max_error_m, .bound_m, .collided_total, (.files_compared | length)]' $C/summary.json\n"
    "if ! jq -e --argjson t $T '.exit == 0 and .reason == \"\" and .min_y_m >= -$t and .collided_total > 0 and (.files_compared | length) > 0 and .steps.count > 0' $C/summary.json > /dev/null; then\n"
    "  print -r -- \"REST-FAIL a particle fell more than kRestTolerance below y = 0, or nothing collided\"; exit 1\n"
    "fi\n"
    "print -r -- \"REST-OK no evaluated particle below -kRestTolerance in any compared dump (min y above)\"\n")
