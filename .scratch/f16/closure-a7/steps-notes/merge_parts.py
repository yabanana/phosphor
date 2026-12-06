#!/usr/bin/env python3
"""Merge the fragment parts (parts/P*.json + P*.md) into STEPS.json + STEPS.md and validate the result.

  python3 -I .scratch/f16/closure-a7/steps-notes/merge_parts.py

STEPS.json = the concatenation of the parts' step lists (ids must be unique); STEPS.md = one `## Orchestrator procedure` section made of the parts'
procedure bodies (each part's own `## Orchestrator procedure` line is dropped).  Exit 1 on a duplicate id or when validate_steps reports a problem.
"""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PARTS = HERE / "parts"
FRAGMENTS = HERE.parent / "steps"   # the fragment folder tools/f16_closure_merge.py reads (moved 2026-12-06: only <WP>.json/.md there)
HEADER = "## Orchestrator procedure"


def main():
    steps, bodies, seen = [], [], {}
    for json_path in sorted(PARTS.glob("P[0-9].json")):
        md_path = json_path.with_suffix(".md")
        part = json.loads(json_path.read_text())
        for step in part:
            if step["id"] in seen:
                print(f"duplicate id {step['id']} in {json_path.name} and {seen[step['id']]}")
                return 1
            seen[step["id"]] = json_path.name
        steps += part
        text = md_path.read_text()
        bodies.append(text.split(HEADER, 1)[1].strip("\n") if HEADER in text else text.strip("\n"))
    (FRAGMENTS / "STEPS.json").write_text(json.dumps(steps, indent=1) + "\n")
    (FRAGMENTS / "STEPS.md").write_text(HEADER + "\n\n" + "\n\n".join(bodies) + "\n")
    print(f"merged {len(steps)} steps from {len(bodies)} parts")
    return subprocess.run([sys.executable, "-I", str(HERE / "validate_steps.py"), str(FRAGMENTS / "STEPS.json"), str(FRAGMENTS / "STEPS.md")]).returncode


if __name__ == "__main__":
    sys.exit(main())
