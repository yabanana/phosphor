#!/usr/bin/env python3
"""F16 supplementary targeted harvest after battery fix F3 (orchestrator, 2026-12-02; triage rows 8.24.d4 / 8.26b.f).

The raster-transport lit specialisations (constant 28 = 11 / 15; transparency_lit_fs, _fs_vc, _csm_fs, _csm_fs_vc; meshlet and indexed
pipelines) missing from shaders/pipelines.mtl4-json make every F15/F16 capture that requests them fail tools/run_checked.py's log rule
(the INFO miss line ends "Failed with error: ...").  This script derives one harvest run per capture whose engine log names such a miss
(the battery's own command, capture/export/report options removed, `--harvest-pipelines RAW` added), runs them one at a time under
tools/gpu_lock.py, then normalises, filters (`--constant 28` + the four functions, `--skip-present`) and drops linked descriptors (RT
runs) exactly as harvest-process.zsh does.  `--merge` writes the script (jq -S); without it nothing in shaders/ changes.

Usage: python3 -I .scratch/f16/harvest-2026-12-02/harvest-f3.py plan  BATTERY_OUT        (list the derived runs)
       python3 -I .scratch/f16/harvest-2026-12-02/harvest-f3.py run   BATTERY_OUT BIN    (GPU: one process at a time)
       python3 -I .scratch/f16/harvest-2026-12-02/harvest-f3.py process [--merge]
"""
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
H = REPO / "build/f16-harvest/f3"
FUNCTIONS = ("transparency_lit_fs", "transparency_lit_fs_vc", "transparency_lit_csm_fs", "transparency_lit_csm_fs_vc")
MISS = re.compile(r"Pipeline archive miss: Transparency lit[a-z ]*\(Failed with error: Specialized function (transparency_lit\w*)")
DROP_WITH_VALUE = ("--capture", "--capture-linear", "--capture-linear-frame", "--capture-linear-accumulate", "--capture-linear-signal",
                   "--capture-linear-level", "--export-reference", "--export-reference-frame", "--report", "--harvest-pipelines")
DROP_FLAGS = ("--export-reference",)
NOLINK = pathlib.Path(__file__).with_name("harvest-nolink.py")


def strip(command):
    """The engine arguments without the binary and without every output option (their values too)."""
    out, args = [], list(command[1:])
    i = 0
    while i < len(args):
        a = args[i]
        if a in DROP_WITH_VALUE:
            nxt = args[i + 1] if i + 1 < len(args) else ""
            i += 1 if (a in DROP_FLAGS and (not nxt or nxt.startswith("--"))) else 2
            continue
        out.append(a)
        i += 1
    return out


def derive(battery_out):
    runs = {}
    for log in sorted(pathlib.Path(battery_out).glob("rows/**/engine.log")):
        missed = sorted(set(MISS.findall(log.read_text(errors="replace"))))
        status = log.with_name("engine.log.status.json")
        if not missed or not status.is_file():
            continue
        command = json.loads(status.read_text())["command"]
        name = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{log.parent.parent.parent.name}-{log.parent.name}")
        rt = "--rt" in command and command[command.index("--rt") + 1] == "on"
        runs[name] = {"args": strip(command), "missed": missed, "rt": rt, "source": str(log)}
    return runs


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    if argv[0] in ("plan", "run", "run-plan"):
        if argv[0] == "run-plan":  # run-plan BIN: the existing plan.json (hand-extended entries kept)
            runs = json.loads((H / "plan.json").read_text())
            argv = ["run", None, argv[1]]
        else:
            runs = derive(argv[1])
            H.mkdir(parents=True, exist_ok=True)
            (H / "plan.json").write_text(json.dumps(runs, indent=1))
        for name, run in runs.items():
            print(name, "rt" if run["rt"] else "-", ",".join(run["missed"]), " ".join(run["args"]))
        if argv[0] == "plan":
            return 0
        binary = argv[2]
        (H / "raw").mkdir(exist_ok=True)
        (H / "logs").mkdir(exist_ok=True)
        for name, run in runs.items():
            raw = H / "raw" / f"{name}.json"
            if raw.is_file() and raw.stat().st_size:
                print(f"{name} skip (raw exists)")
                continue
            with open(H / "logs" / f"{name}.log", "w") as log:
                code = subprocess.run(["python3", "-I", "tools/gpu_lock.py", binary, *run["args"], "--harvest-pipelines", str(raw)],
                                      cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
            text = (H / "logs" / f"{name}.log").read_text(errors="replace")
            marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
            print(f"{name} rc={code} EXIT={marker[-1] if marker else 'none'} raw={'yes' if raw.is_file() else 'no'}")
        return 0
    if argv[0] == "process":
        before = REPO / "shaders/pipelines.mtl4-json"
        plan = json.loads((H / "plan.json").read_text())
        (H / "norm").mkdir(exist_ok=True)
        (H / "kept").mkdir(exist_ok=True)
        finals = []
        filt = ["--constant", "28"] + [w for f in FUNCTIONS for w in ("--function", f)]
        for name, run in plan.items():
            raw = H / "raw" / f"{name}.json"
            if not raw.is_file():
                print(f"{name} NO RAW")
                return 1
            doc = json.loads(raw.read_text())
            for lib in doc.get("libraries", []):
                lib["path"] = "@PHOSPHOR_METALLIB@"
            if len(doc.get("libraries", [])) != 1:
                print(f"{name} STOP libraries={len(doc.get('libraries', []))}")
                return 1
            norm = H / "norm" / f"{name}.json"
            norm.write_text(json.dumps(doc, sort_keys=True, indent=2))
            kept = H / "kept" / f"{name}.json"
            r = subprocess.run(["python3", "-I", "tools/filter_pipeline_harvest.py", str(norm), *filt, "--skip-present", str(before),
                                "--output", str(kept)], cwd=REPO, capture_output=True, text=True)
            if r.returncode:
                print(f"{name} FILTER FAILED: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
                return 1
            final = kept
            if run["rt"]:
                nolink = H / "kept" / f"{name}.nolink.json"
                r = subprocess.run(["python3", "-I", str(NOLINK), str(kept), str(nolink)], cwd=REPO, capture_output=True, text=True)
                if r.returncode:
                    print(f"{name} NOLINK FAILED: {(r.stdout + r.stderr).strip()[-300:]}")
                    return 1
                final = H / "kept" / f"{name}.final.json"
                r = subprocess.run(["python3", "-I", "tools/filter_pipeline_harvest.py", str(nolink), *filt, "--output", str(final)],
                                   cwd=REPO, capture_output=True, text=True)
                if r.returncode:
                    print(f"{name} REFILTER FAILED: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
                    return 1
            counts = {k: len(v) for k, v in json.loads(final.read_text()).get("pipeline_descriptors", {}).items()}
            print(f"{name} kept {counts}")
            finals.append(str(final))
        if "--merge" in argv:
            merged = H / "merged.json"
            r = subprocess.run(["python3", "-I", "tools/merge_pipeline_harvests.py", "--output", str(merged), str(before), *finals], cwd=REPO)
            if r.returncode:
                print("MERGE FAILED")
                return 1
            text = subprocess.run(["jq", "-S", ".", str(merged)], capture_output=True, text=True, check=True).stdout
            before.write_text(text)
            print("merged into shaders/pipelines.mtl4-json")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
