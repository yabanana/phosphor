"""Replay the CPU judge steps of P2.json (the real argv strings) on attempt-5/6 evidence; judged like Battery.judge (exit + regexes)."""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p2common import A5, A6, REPO, run  # noqa: E402

steps = {s["id"]: s for s in json.loads((pathlib.Path(REPO) / ".scratch/f16/closure-a7/steps-notes/parts/P2.json").read_text())}
CHK = A6 + "/f16-check/a1"
MAP = {"CHECK": CHK, "ROOT": REPO, "STEP of 9.22b.c3": A5 + "/rows/09/9.22b.c3/r1",
       "STEP of 8.26b.f": A5 + "/rows/08/8.26b.f/r1", "STEP of 8.27.h": A5 + "/rows/08/8.27.h/r1"}
REPLAY = ["STEPS.23-174-absence", "STEPS.23b-132-absence", "STEPS.23-178-levels", "STEPS.26b-106-table", "STEPS.27-119-table", "STEPS.31b-82-pause", "STEPS.32-124-still", "STEPS.34-148-rest"]


def verdict(step, code, text):
    ok = code in ([step["expect_exit"]] if isinstance(step["expect_exit"], int) else step["expect_exit"])
    for regex in step.get("expect_regex", []):
        ok = ok and re.search(regex, text, re.M) is not None
    for regex in step.get("reject_regex", []):
        ok = ok and re.search(regex, text, re.M) is None
    return "PASS" if ok else "FAIL"


bad = 0
for sid in REPLAY:
    step = steps[sid]
    code, text = run(step["argv"][2], MAP)
    v = verdict(step, code, text)
    bad += v != "PASS"
    print(f"{sid:28} exit {code} {v}   {text.strip().splitlines()[-1][:110]}")
sys.exit(1 if bad else 0)
