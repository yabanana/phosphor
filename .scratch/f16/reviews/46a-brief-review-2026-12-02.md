# Independent review of DRAFT briefs 46a / 46a1 (2026-12-02, Opus reviewer, at fefca4f9; probes in scratchpad/rev46a-1/, substituted copies in rev46a-2/ both validate)

Findings, most severe first (reviewer's text, condensed by the orchestrator; evidence file:line as given).

F1 (46a:335, :346; 46a1 C3 43/44a) Rows 17.1-17.3 and 21.2 cannot pass through f16_gates.py: the lock is taken twice. f16_gates wraps every
weight-2 gate in `heavy_lock.py run --weight 2` (tools/f16_gates.py:29-33), which flocks /tmp/phosphor-gpu-verification.lock
(tools/heavy_lock.py:27, :170-173, :223). 43-RUN / 43-APPLE9 / 43-VALIDATE run f16_corpus.py, which flocks the same file non-blocking via
f15_corpus.gpu_lock (tools/f15_corpus.py:88-99, used at tools/f16_corpus.py:1374), ignoring F16_HEAVY_LOCK_WEIGHT -> busy wait then fail.
44A-FIXTURE runs f15_transport_check.py whose held_lock takes a BLOCKING flock (:204-216) -> deadlock until the 2400 s timeout. The briefs say
to run these directly (43.md:883 "the runner takes the GPU lock itself, never wrapped"; 44a.md:700). Correction: run these four gates as
direct `self` steps, cwd {ROOT}, cmd and control from f16_brief.read_from_phase, judged with f16_gates.evaluate's rules (gate exit + regex;
control expect_exit / regex); validate_step rejects f16_gates.py for any gate whose tools take a raw flock. Other gate-class gates (03-REPORT,
20A1 x3, 20B-LAG-FLAGS, 20B1-F7F8, 26A1 x2, B0-SL-1, 25B-RED, 44c-FIXTURE, 45-SMOKE-A/B, 01a-QUIET) honour the heavy lock: clean.

F2 (46a:459-467, :408-417; 46a1:436-449) The row-18 `rest` invocation dies or goes RED by construction. Three script keys without a rig
(dec-overflow, dec-overflow-textured, dec-overflow-normal) are active: run_script raises RegistryError -> parser.error exit 2, later keys
unjudged. Eleven variant-only keys land in the plain run (6 ovf-pair, 2 pr-ovf-pair, ras-thin-rough@overflow, ras-blended-pane@overflow,
route-mixed@m1-roi) and return pass False (tools/f16_keys/13b.py:97-100, 26.py:204-206, :382-384). Rows 19 / 22: capture-rest keeps the two
ras1-variant @overflow keys -> RED. 18.C (1) requires an entry for every non-retired key but the three base keys never get one (46a1 sets
exclusions "18": none). Correction: rest / capture-rest exclude script keys without `rig` (only /rig= derived keys run) and variant-only kinds
(ovf-pair, pr-ovf-pair, m1-roi, ras1-variant named @overflow); completeness counts derived keys for their base key and variant-run entries for
variant-only keys; 46a1's rows.json lists these keys with a `why`; extend T12.

F3 (46a:190, :213, :322, :330, :425; ticket "resumable per row") {STEP} = rows/NN/<id> also holds log.txt: f15_permutations (15.1, :431-432)
and f15_walk_clip_check (12.19, :134-136) refuse a non-empty --out. Re-running a row reuses non-empty folders (f15_check refuses non-empty
scenario folders :2585-2588; A8(h) copytree and 17.pre1 copy refuse an existing target) -> --from N after a failure in row N cannot work.
Correction: logs as siblings (rows/NN/<id>.r<k>.log); {STEP} = rows/NN/<id>/r<k> (k = invocation index); nothing deleted; "{STEP of X}"
resolves to X's newest PASS run.

F4 (46a:230-252, step 0 :701-703) Lock-class table wrong / incomplete. f15_reactive_check.py takes the lock itself (:169-193) but is listed
caller-locked (step 0's rg then STOPs the writer). f15_residue_check.py takes it through f15_fixture_scene.capture (:164-167; residue :33-35,
:296) — "no lock code at all" is wrong; under {LOCK} it busy-loops 3600 s then exits 4; step 0's rg (gpu_lock|gpulock) misses the indirect
lock. Missing (used by 46a1 C3 and 35b's procedure): self-locking f13_f14_check.py (:652); CPU-only f16_reference.py, f16_lit_compare.py,
f16_vc_assets.py, f16_absence.py --f13-f14, f16_collect.py, stat, jq, diff; no derivable class for `zsh -c` steps (13b1.c, 20a.c, 43.g; the
`command` type has no `lock` field); a venv interpreter path (…/quality-venv/bin/python tools/f7_f8_check.py); transparency of env / bash /
zsh never stated. Busy exits are not all 4: f15_permutations exits 3 (:439-440); f13_f14_check raises RuntimeError (exit 1). Consequence:
46a1's plan fails "no lock class". Correction: fix the table; a required `lock` field for `zsh -c` steps, which the validator scans for GPU
tools; a busy-exit list per tool.

F5 (46a T13 :539-541, T16 :549-550; 46a1 tests) T13 / T16 assert plan output on the real repo with "no manifest" / "not-planned lines": once
46a1 adds rows.json f16_battery_python goes red and 46a1 cannot edit test_f16_battery.py. Correction: plan / run take --manifest DIR; T13 /
T16 use an empty temporary directory (and a synthetic manifest for the planned case).

F6 (46a1 allow :646-676, C3) 46a1 can never be green: at its base 46a.md + 46a-report.md exist so 46a counts as merged under A9 (46a1 too
after its report); tools/f16_battery/46a.json / 46a1.json are not in allow and C3 has no lines -> M1 / check-manifest red. Correction: add
both files, or exclude 46a / 46a1 / 46b (and their splits) from the rule.

F7 (46a:430 rule; 46a1 C9 M1 / M2, C10) After 46a1 merges, the coverage test breaks every later ready run (full ctest at a branch tip holding
its own <id>-report.md without a json, which only the merge can add; any orchestrator edit of a procedure text does the same). Correction: the
unit test validates only the files present, their hashes and its own typed set; completeness by preflight 0.2 / check-manifest (or briefs
without an `<id>: merge` commit exempt).

F8 (46a:200, :227) Step timeouts too short, orphan GPU processes. subprocess.run(timeout=) kills only the direct child (gpu_lock.py / zsh /
uv) so phosphor survives without the lock (f16_check.py run_backend docstring records this, review of 38c1). Default 7200 s is below known
durations (F13/F14 corpus 2h45, docs/F15_HANDOFF.md:278-280; row 18.1 ~450 keys plus clips; 8.1 may re-render references). Correction:
start_new_session + killpg on timeout and on the driver's SIGINT / SIGTERM; typed per-row timeouts (9.1 >= 4 h, 18.1 >= 8 h, 8.1 >= 6 h).

F9 (46a:127-128, R11 :588-592, A8(f) :418-422) R11's allocation figures wrong and the scan misses rows. 01b: f15-check report.json 16-123 (not
16-94); f13-f14 renderer.json (no report.json) 61-426 over 89 cases; apple9-f15 <s>-<fam>.json 85-97; corpus report.json 0. A8(f) globs only
report.json so rows 9 / 11 are never scanned; gate outputs of rows 16 / 17 / 21 are under {ROOT}/build/f16-gate*, outside {O}/rows.
Correction: fix the numbers and the scan set (renderer.json, *-native.json / *-apple9.json, the gate output folders).

F10 (46a:294, R15) Step 6.3 (JIT) passes trivially: specular-grid-sun is legacy-lighting -> f15_check.capture_command emits --rt off (:1451);
RT reflections need RT (reflection_passes.cpp:204) so reflection_rt_lobe is never requested. Correction: replace_options(..., ["--rt","on",
"--reflections","rt","--no-pipeline-archive"]) plus proof that the lobe was compiled; note the ticket's "every pipeline at run time" is
covered by archive_check's no-archive baseline (6.1).

F11 (46a:381-383, :266) Self-test control 6 does not test the row-11 comparator (same files_identical primitive as control 2; never exercises
A8(d): scenario list, PNG naming, steps.txt; the six f16_apple9 scenarios are byte-identical native vs apple9). Correction: call apple9_f15()
on a synthetic out (links to baseline files) with one <s>-apple9.png swapped for a different image; it must name exactly that scenario.
Row 1.7 must name --image-diff {B}/image_diff.

F12 (46a:408-417, owner items :731-741) Completeness fails on PAR-2 by construction: pending:PAR-2:30 belongs to 30 (merged) and no brief lands
it (32.md:515, 32b.md:35 say it is 30's). A8(e)(2) also counts gated-False pending keys (lit-grid-half/bg=1, vc-unlit-blend/bg=1,
cull-lit/normal-tex=1 — 19b lands these —, fog-pane@csm — 17b). Correction: a PAR-2 item; restrict (2) to gated keys, list the others.

F13 (46a:450-451; ticket orchestrator note; 42b.md:801-803; 20b1.md:651, :657) No battery pause before each clip invocation; the binding note
requires `battery_pause.py --rest 120 --low 40 --high 60` before EVERY clip --run. Correction: the clip type runs a pause step before each
invocation.

F14 (46a:283, R4 :564-566, :360-364) Disk: clips keep ~24 GB (blend, 20b1.md:656) + glass ~same + decal (42b R8 50.2 GB stop rule) + fog
groups; plus ~10 marker builds and the floor archive; free 179 GiB; nothing deleted and a new attempt re-captures every clip -> a second row-18
attempt cannot fit; step 0.6 is report-only. Correction: 0.6 fatal when the sum of disk_gib exceeds free space; a new attempt links the clip
folders of the previous one; N = max index + 1, not 1 + count; the 18.C line names its attempt (rows 19 / 22 select the folder from
steps.txt; the line format carries no attempt id today).

F15 (46a:297; 46a1 C3 04.a :118-119) Row 6's activation runs not covered (f16_activation_check.sh on activation-toggle, route-toggle,
ras-volume-toggle, decal-toggle and the particle emitter rig, each without --pipeline-sync; kToggleRigs launch_options_f16.cpp:285). 46a has
no fixed step; 46a1 covers only route-toggle (24.e) and decal-toggle (38c.d); "04.a row:6" points at no step. Correction: fixed steps
(activation-toggle, the emitter rig) and a pending trigger for ras-volume-toggle (27 / 27a1).

F16 (46a:184-186, :191) Placeholders not expandable at plan time: {SHA} before binary.sha256 exists (plan --row 24 exits 2); the Debug
configure reads {ROOT}/CMakeUserPresets.json, absent at plan time. Correction: compute deps with f16_user_presets.user_presets(DEFAULT_CACHE)
(pure, :54-59); print {SHA} / <newest attempt> literally in plan output. T6's fake image_diff script and T13's git calls contradict "no test
starts a subprocess": add an injectable query function.

F17 (46a:389-395) Row 2.2 fails by construction: tools/test_f16_build.py and tools/test_f16_writer_audit.py (B0 harness) are registered
nowhere; A8(a)'s "every tools/test_f16_*.py" is stricter than the ticket. Correction: an exclusion list with the reason.

F18 (46a:281, :278) Preflight misses external inputs: main checkout assets/sponza/Sponza.gltf (f16_exact.sh:25-27, f16_band, f16_absence); the
f13 / f15-ms clip folders (f16_corpus_freeze.sh:33-41); reference-f6base / -f6mesh; quality-venv; TERRAIN_MATERIALS_DIR; the uv offline
cache. 0.1 (clean tree) would fail today on an untracked review file (transient). Correction: preflight checks every external input.

F19 (46a1 C4 :409-434, C3) Missing markers: pre-19 = 540a3206 = a64bc9b9^1 (19.md:1534, :1541); pre-35b = a64bc9b9 = fefca4f9^1 (35b R12
requires 0-ULP identity of four particle keys against it: REQUIRED); C3 lines for 19 and 35b missing. pre-13b: 13b.md:1006 says
"immediately before" the merge = c0fc8c9c (599bcffd^1); the branch is 7a165041 (commit a4853626); trees differ by 0 engine files (only
tools/f16_keys/11.py and tests) -> keep 7a165041 with this evidence in `why`, forbid cwd: marker runs on 11's keys. pre-14a: 14a.md:2253-2255
required pre-14a-identity at 84e3c066 (ed39ccf9^1), never created; engine-identical (only f16_keys/18a.py, 39.py differ) -> pre-14a serves
both. The other 16 first-parent markers match.

F20 (minor) A2 (:170) "never writes {PHASE}/build" but {O} = {PHASE}/build/f16-final. Row 22: the ticket wants shader validation only where
no RT kernel runs (a9_sync.sh sv=0 for --rt on), but --validate always sets it (f16_check.py:368-369); unrecorded (16.md:1275, 15a.md:1755 ran
sv on RT rigs). Row 24's --only 10 --fat needs 25.2 first. The head.txt rule blocks any phase commit during the two-day battery: compare code
paths only. The orchestrator procedure should stop gpu_process_watch during the battery (gpu_lock-wrapped steps count as offenders, watch
docstring :3-11). ~11 extra worktrees add git polling load (W1-R2) and can disturb row 24's quiet window. The DEC-3 "no control" exception
is unnecessary: the registry gives DEC-3 the control `identity`.

F21 (size) 46a ~2x f16_corpus.py (1597 lines) plus ~1500 lines of tests: beyond one session. Cut: 46a = A1-A8, A10 with the manifest-free
default row 18; 46a2 = A9 (schema, check-manifest, markers 1.8, prep, pending, partition, T12 / T15). 46a1: 104 files transcribing 234 KB of
procedure text and ~120 own commands: beyond one session; cut by range (01a-13b1 plus the four support files and the test / 14a-26c /
30-B0 plus 17b / 19 / 35b); each test asserts its own range; completeness only by preflight 0.2 (also fixes F7).

Checked clean (reviewer): R5 (f16_check.py:651-659, 09c.md:195-196); R6; R7 / R8; R12 (386 from W1-R2); R13; R16; the zsh entry (exec
caffeinate propagates the exit code; ${0:A:h:h} braced); GPU safety of plan / self-test / check-manifest (no Metal device); R2 path
resolution; weight-2 gate classes (44 total; spot-checked 20); REQUIRED_CONTROLS match the registry (481 / 340 / 93 / 28 / 20, 12 inactive
rows); W11-R1 handled; the split is file-disjoint; red steps real; tests registered; pending triggers P1-P4b match and none fires.
