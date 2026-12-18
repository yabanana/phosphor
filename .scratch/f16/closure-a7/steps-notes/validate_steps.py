#!/usr/bin/env python3
"""Validate a closure step fragment against the manifest schema of tools/f16_battery.py (check-manifest, per-brief mode), CPU only.

  python3 -I .scratch/f16/closure-a7/steps-notes/validate_steps.py FRAGMENT.json FRAGMENT.md [--stem a7s] [--repo DIR]

FRAGMENT.json: a JSON list of steps (the closure manifest `steps` of the brief `a7s`; ids `STEPS.<label>`); FRAGMENT.md: the procedure text
the steps' `anchor` fields quote.  The script builds a throwaway briefs folder (`<stem>.md` + `<stem>-report.md`) and manifest folder
(`<stem>.json`) under a temporary directory and calls f16_battery.check_manifest(only=[stem]).  Exit 0 = no problem.
"""
import argparse
import json
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_file")
    ap.add_argument("md_file")
    ap.add_argument("--stem", default="STEPS")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--extra-marker", action="append", default=[], metavar="NAME=SHA", help="a marker entry added to the temporary markers.json")
    args = ap.parse_args()
    repo = pathlib.Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "tools"))
    import f16_battery  # noqa: E402

    steps = json.loads(pathlib.Path(args.json_file).read_text())
    # `supersedes` is a merge-time field: tools/f16_closure_merge.py applies it to the old manifests and drops it from 46c.json
    steps = [{k: v for k, v in step.items() if k != "supersedes"} if isinstance(step, dict) else step for step in steps]
    md =pathlib.Path(args.md_file).read_text()
    stem = args.stem
    brief = {"ticket": "46", "wave": 17, "base": "0" * 40, "allow": ["tools/f16_battery/x.json"], "red": {"kind": "gpu", "reason": "closure steps"},
             "tests": [], "gates": []}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "briefs").mkdir()
        (tmp / "manifest").mkdir()
        text = "# closure steps\n\n## Orchestrator procedure\n\n" + md.split("## Orchestrator procedure", 1)[-1].lstrip("\n")
        text += "\n\n## Brief\n\n```json f16-brief\n" + json.dumps(brief) + "\n```\n"
        (tmp / "briefs" / f"{stem}.md").write_text(text)
        (tmp / "briefs" / f"{stem}-report.md").write_text("report\n")
        sha = f16_battery._procedure_sha256(tmp / "briefs" / f"{stem}.md")
        # the committed markers (plus --extra-marker) and the recorded patches of tools/f16_battery/patches (a patch-run's patch must exist there)
        markers_path = repo / "tools" / "f16_battery" / "markers.json"
        if markers_path.is_file():
            markers_doc = json.loads(markers_path.read_text())
            for item in args.extra_marker:
                name, _, sha_ = item.partition("=")
                markers_doc["markers"][name] = {"commit": sha_, "source": f"commit {sha_}", "why": "validation only"}
            (tmp / "manifest" / "markers.json").write_text(json.dumps(markers_doc))
        patches = repo / "tools" / "f16_battery" / "patches"
        if patches.is_dir():
            shutil.copytree(patches, tmp / "manifest" / "patches")
        doc = {"schema": "phos.f16-battery-brief.v1", "brief": stem, "procedure_sha256": sha, "gates": {}, "steps": steps}
        (tmp / "manifest" / f"{stem}.json").write_text(json.dumps(doc))
        problems, lines = f16_battery.check_manifest(repo, tmp / "manifest", tmp / "briefs", only=[stem])
    for line in lines:
        print(line)
    for problem in problems:
        print("PROBLEM:", problem)
    print(f"{len(steps)} steps, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
