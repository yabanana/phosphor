"""Generate WP BAT's closure fragment (.scratch/f16/closure-a7/steps/BAT.json + BAT.md): decision D1 shader-validation twins."""
import json
import pathlib
import shlex
import sys

W = pathlib.Path(__file__).resolve().parents[5]   # the repo root (this file: .scratch/f16/closure-a7/steps-notes/bat/)
MANIFESTS = W / "tools" / "f16_battery"
OUT = W / ".scratch" / "f16" / "closure-a7" / "steps"

# original step id -> the ticket box its twin closes (open-boxes.txt), or the D1 coverage note
TWINS = {
    "15a.c1": "D1 coverage (15a RT rig, API layer only in row 22)",
    "15a.c2": "D1 coverage (15a RT rig with --debug-transparency-indexed)",
    "15a.c3": "D1 coverage (15a corpus plane, RT)",
    "16.e1": "D1 coverage (16 DDGI furnace rig, RT)",
    "17.d5": "D1 coverage (17 fog pane, RT shadows)",
    "26c.c5": "D1 coverage (26c TransmissionTest, RT reflections)",
    "34b.f": "D1 coverage (34b RT rig)",
    "35b.f2": "box 35b:164 (0 validation messages on particles-fog)",
    "37.c1": "D1 coverage (37 decal-mask-appear; the twin adds --pipeline-sync, the no-sync path is BAT.sv-async-37-c1)",
    "38b1.d1": "box 38b1:243 (decal-appear readiness rig with sync: the no-sync readiness path is BAT.sv-async-38b1-d1)",
    "38b1.e": "box 38b1:243 (API + shader validation clean on decal-footprint)",
    "38b2.e": "box 38b2:134 (shader validation of the 38b2 RT rig)",
    "38c.e1": "D1 coverage (38c decal-footprint rig)",
    "38c.e2": "D1 coverage (38c decal-footprint under the forced overflow)",
    "39.e1": "box 39:140 (shader validation of the 39 RT rig)",
    "40.e1": "box 40:152 (API + shader validation clean, first rig)",
    "40.e2": "box 40:152 (API + shader validation clean, second rig)",
    "41.e": "box 41:196 (decal-attached with sync: the no-sync readiness path is BAT.sv-async-41-e)",
    "41.f1": "box 41:196 (API + shader validation clean on decal-attached)",
    "42b.d": "box 42:134 (validation layers on decal-custom, now with shader validation)",
}
SKIPPED = {
    "35a.d1": "PAR5's `35a.p5v1` runs the same renderer arguments under API + shader validation (bat2: one entry per check)",
    "35a.d2": "PAR5's `35a.p5v2` runs the same renderer arguments under API + shader validation (bat2: one entry per check)",
    "38b1.d2": "the same decal-appear rig as 38b1.d1 with another capture signal (the twin of 38b1.d1 covers its kernels)",
    "15a2.c3": "a marker step on pre-15a2 (the pre-fix binary): D1 validates the shipped binary",
    "15a2.c1": "the same renderer arguments as 15a.c2 (its twin covers them)",
}
# bat4: the no-sync readiness paths under API + shader validation (decision D1 refined: `async: true`, never an image comparison):
# original step id -> (the boxes, the async_why, the rig's own non-image verdict: "decals" = its DECALS check lines, "pipelines" = its
# PIPELINES line with 0 fallback draws, option values replaced in the original arguments)
ASYNC_TWINS = {
    "37.c1": ("box 37:194 (activation without --pipeline-sync, 0 validation lines)",
              "box 37:194 asks for the activation run without --pipeline-sync with 0 validation lines; the judge reads the exit, the validation "
              "lines and the DECALS check lines (an in-frame check), never an image; --frames 2048 instead of 64: under shader validation the "
              "decal pipelines compile later than the 68 frames left after the decal appears (attempt-6 binary, bat4 dry run: 128 check frames "
              "absent, deferred_frames_total 68), so the run lasts until the activation it checks", "decals", {"--frames": "2048"}),
    "38b1.d1": ("boxes 38b1:240 (readiness without --pipeline-sync) and 38b1:243 (API + shader validation clean)",
                "boxes 38b1:240 / 38b1:243: the decal-appear readiness run without --pipeline-sync under shader validation; the judge reads the "
                "exit, the validation lines and the PIPELINES fallback draws; the guide-albedo sequence it writes is never compared", "pipelines",
                {}),
    "41.e": ("boxes 41:198 (readiness without --pipeline-sync) and 41:196 (API + shader validation clean)",
             "boxes 41:198 / 41:196: the decal-attached readiness run without --pipeline-sync under shader validation; the judge reads the exit, "
             "the validation lines and the DECALS check lines (an in-frame check), never an image", "decals", {}),
}
SV_ENV = {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_WARNING_MODE": "nslog", "MTL_SHADER_VALIDATION": "1", "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1"}
FLAGS = ("--no-pipeline-archive", "--pipeline-sync")


def steps_by_id():
    found = {}
    for path in sorted(MANIFESTS.glob("*.json")):
        doc = json.loads(path.read_text())
        for step in doc.get("steps", []):
            found[step["id"]] = step
    return found


def renderer_words(step):
    """The renderer's own option words (after {BIN}) of a plain argv or of the {BIN} segment of a zsh -c string."""
    argv = step["argv"]
    if "{BIN}" in argv:
        return argv[argv.index("{BIN}") + 1:]
    text = argv[-1]
    for segment in text.split(";"):
        words = shlex.split(segment)
        if "{BIN}" in words:
            return words[words.index("{BIN}") + 1:]
    raise SystemExit(f"{step['id']}: no {{BIN}} word")


def twin(step, box):
    words = renderer_words(step)
    words = [*words, *(flag for flag in FLAGS if flag not in words)]
    overflow = "--debug-meshlets-corrupt" in words
    label = "sv-" + step["id"].replace(".", "-")
    renderer = " ".join(shlex.quote(w) if not w.startswith("{") else w for w in words)
    if overflow:
        shell = (f"set -e; python3 -I tools/run_checked.py --record {{STEP}} --expect-exit 1 --timeout 900 -- {{BIN}} {renderer}; "
                 "grep -q -E 'overflow: overflow [1-9]' {STEP}/log.txt; mkdir -p {STEP}/metal; cp {STEP}/record.json {STEP}/metal/record.json; "
                 "grep -v -e '^MESHLETS' -e '^EXIT 1$' {STEP}/log.txt > {STEP}/metal/log.txt; python3 -I tools/f16_collect.py {STEP}/metal --only metal")
    else:
        shell = (f"set -e; python3 -I tools/run_checked.py --record {{STEP}} --timeout 900 -- {{BIN}} {renderer}; "
                 "python3 -I tools/f16_collect.py {STEP} --only metal")
    anchor = f"`BAT.{label}`: twin of `{step['id']}`"
    entry = {"id": f"BAT.{label}", "anchor": anchor, "class": "step", "row": 22, "type": "command",
             "why": f"decision D1: {step['id']}'s renderer arguments under API + shader validation with --no-pipeline-archive --pipeline-sync; {box}",
             "argv": ["{LOCK}", "zsh", "-c", shell], "lock": "gpu_lock", "env": dict(SV_ENV), "expect_exit": 0,
             "expect_regex": ["^PASS: ", "^collected: nothing$"]}
    line = (f"- {anchor} (row {step.get('row')}, {'forced overflow, exit 1 expected; ' if overflow else ''}"
            f"{box}): `{step['id']}`'s renderer arguments, flags added where absent, under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`; "
            "PASS of `run_checked` and `collected: nothing` from `f16_collect --only metal` (0 messages).")
    return entry, line, " ".join(words)


def async_twin(step, box, why, verdict, values):
    """The no-sync readiness path of `step` under API + shader validation: its renderer arguments with --no-pipeline-archive and WITHOUT
    --pipeline-sync, `async: true`.  Judged: run_checked PASS (exit 0, no [ERROR] / FAIL / validation error line), `collected: nothing`, the
    log's "Metal GPU Validation Enabled", 0 validation / [ERROR] lines and the rig's own non-image verdict.  `values`: option -> new value."""
    words = [w for w in renderer_words(step) if w != "--pipeline-sync"]
    for option, value in values.items():
        if words.count(option) != 1:
            raise SystemExit(f"{step['id']}: {option} must appear once to be replaced")
        words[words.index(option) + 1] = value
    words += [] if "--no-pipeline-archive" in words else ["--no-pipeline-archive"]
    label = "sv-async-" + step["id"].replace(".", "-")
    renderer = " ".join(shlex.quote(w) if not w.startswith("{") else w for w in words)
    checks = {"decals": ("p=$(grep -c '^DECALS check frame [0-9]* | PASS' {STEP}/log.txt || true); "
                         "a=$(grep -c '^DECALS check frame [0-9]* | absent' {STEP}/log.txt || true); "
                         "echo \"DECALS check lines: PASS $p absent $a\"", "^DECALS check lines: PASS [1-9][0-9]* absent [0-9]+$"),
              "pipelines": ("grep -E 'fallbacks [0-9]+ [(]draws 0[)]' {STEP}/log.txt", "fallbacks [0-9]+ \\(draws 0\\)")}
    check, regex = checks[verdict]
    shell = (f"set -e; python3 -I tools/run_checked.py --record {{STEP}} --timeout 900 -- {{BIN}} {renderer}; "
             "python3 -I tools/f16_collect.py {STEP} --only metal; "
             "grep -q 'Metal GPU Validation Enabled' {STEP}/log.txt; echo 'shader validation: enabled'; "
             "n=$(grep -c -E '^\\[ERROR\\]|Validation Error|Invalid Metal usage' {STEP}/log.txt || true); echo \"validation/[ERROR] lines: $n\"; "
             + check)
    anchor = f"`BAT.{label}`: async twin of `{step['id']}`"
    entry = {"id": f"BAT.{label}", "anchor": anchor, "class": "step", "row": 22, "type": "command",
             "why": f"decision D1 refined: {step['id']}'s no-sync renderer arguments under API + shader validation with --no-pipeline-archive, "
                    f"no --pipeline-sync (async); {box}",
             "argv": ["{LOCK}", "zsh", "-c", shell], "lock": "gpu_lock", "env": dict(SV_ENV), "async": True, "async_why": why, "expect_exit": 0,
             "expect_regex": ["^PASS: ", "^collected: nothing$", "^shader validation: enabled$", "^validation/\\[ERROR\\] lines: 0$", regex]}
    changed = "".join(f", `{option} {value}`" for option, value in values.items())
    line = (f"- {anchor} (row {step.get('row')}, {box}): `{step['id']}`'s renderer arguments with `--no-pipeline-archive`{changed} and without "
            "`--pipeline-sync`, under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, `async: true`; PASS of `run_checked`, `collected: nothing`, "
            "`Metal GPU Validation Enabled` in the log, 0 validation / [ERROR] lines and "
            + ("at least one `DECALS check ... | PASS` line (a FAIL line fails `run_checked`)" if verdict == "decals"
               else "the PIPELINES line with `(draws 0)`") + "; no image is compared.")
    return entry, line


def backend(name, box, regex_name):
    label = f"sv-{name}"
    anchor = f"`BAT.{label}`: every renderer process of the {name} backend"
    entry = {"id": f"BAT.{label}", "anchor": anchor, "class": "step", "row": 22, "type": "command",
             "why": f"decision D1, box {box}: tools/f16_backend_validation.py runs the {name} backend's own renderer commands under API + shader validation",
             "argv": ["{LOCK}", "python3", "-I", "tools/f16_backend_validation.py", "--backend", name, "--binary", "{BIN}", "--out", "{STEP}"],
             "expect_exit": 0,
             "expect_regex": f"^backend validation: {regex_name}: [1-9][0-9]* processes, 0 messages, 0 runs with an unexpected exit$"}
    line = (f"- {anchor} (box {box}): `tools/f16_backend_validation.py --backend {name}` builds each command with the backend's own builder, "
            "adds `--no-pipeline-archive` where absent, runs it under `f16_check.VALIDATE_ENV`; met when every process exits as expected "
            "(1 under the forced overflow) with 0 messages of the shared allowlist.")
    return entry, line


def main():
    found = steps_by_id()
    entries, lines, seen = [], [], {}
    for sid, box in TWINS.items():
        entry, line, key = twin(found[sid], box)
        if key in seen:
            SKIPPED[sid] = f"the same renderer arguments as {seen[key]} (its twin covers them)"
            continue
        seen[key] = sid
        entries.append(entry)
        lines.append(line)
    async_lines = []
    for sid, (box, why, verdict, values) in ASYNC_TWINS.items():
        entry, line = async_twin(found[sid], box, why, verdict, values)
        entries.append(entry)
        async_lines.append(line)
    pyr, pyr_line = backend("pyramid", "23:182", "pyramid")
    dc, dc_line = backend("depth-copy", "23b:149", "depth-copy")
    entries += [pyr, dc]
    md = ["#### Decision D1: shader validation of the RT rigs (WP BAT)", "",
          "Decision D1 of the closure plan lifts the F15 rule \"shader validation only where no RT kernel runs\" (F15's corpus, chess and reactive",
          "checks and F9-K1 already ran RT under shader validation).  Every shader-validated renderer run carries `--no-pipeline-archive` (Metal",
          "rejects archive lookups under shader validation) and `--pipeline-sync`, unless the step declares `async: true` with `async_why`: a run",
          "that compares no image (without `--pipeline-sync` the images depend on compile timing; check-manifest refuses an image comparison or",
          "image judge on an async step's outputs, refined 2026-12-06).  check-manifest enforces all of it.  The row-22 f16_check parts gain",
          "`<id>.sv` (the RT capture keys under `--validate`, own folder, a `validation-count` line per key); the API-only command steps of the RT",
          "rigs get the twins below, in row 22.  Expected: 0 messages everywhere (the one RT rig run ahead, `38b1.e`'s arguments on attempt 6's",
          "binary, was clean: PASS, `collected: nothing`).", "",
          "Twins (one per distinct renderer argument set):", "", *lines, "",
          "Not twinned: " + "; ".join(f"`{k}`: {v}" for k, v in SKIPPED.items()) + ".", "",
          "Async twins (bat4): the no-sync readiness paths, shader-validated without `--pipeline-sync` (`async: true`, never an image "
          "comparison):", "", *async_lines, "",
          "Script-key backends (their processes set no validation environment):", "", pyr_line, dc_line, ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "BAT.json").write_text(json.dumps(entries, indent=2) + "\n")
    (OUT / "BAT.md").write_text("\n".join(md))
    print(f"{len(entries)} entries -> {OUT / 'BAT.json'}")


if __name__ == "__main__":
    sys.exit(main())
