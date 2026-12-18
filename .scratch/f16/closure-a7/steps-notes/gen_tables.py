"""Build the box -> step -> dry-run result tables of reports/STEPS.md from STEPS.json and the dry-run tables."""
import json
import pathlib
import re
import sys

W = pathlib.Path("/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-a8c0c2f81221121a0")
STEPS = json.loads((W / ".scratch/f16/closure-a7/steps/STEPS.json").read_text())
OUT = pathlib.Path(sys.argv[1])          # the dry-run --out folder
TABLES = sys.argv[2:] or ["dry-run-B.md", "dry-run-C.md", "dry-run-D.md"]

results = {}
for name in TABLES:
    path = OUT / name
    if not path.exists():
        continue
    for line in path.read_text().splitlines()[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        sid, verdict, exit_code, last = cells[0], cells[1], cells[2], "|".join(cells[3:])
        short = sid.split(".", 1)[1] if "." in sid else sid
        results[short] = (verdict, exit_code, last)

BOX = re.compile(r"(?:^|\s)(\d+[a-z0-9]*:\d+)(?=[\s,)]|$)")
rows = []
for step in STEPS:
    why = step["why"]
    head = why.split(" ")[0:6]
    boxes = []
    for token in re.split(r"\s+", why)[:8]:
        token = token.strip(",)(")
        if re.fullmatch(r"\d+[a-z0-9]*:\d+", token):
            boxes.append(token)
        elif boxes:
            break
    if why.startswith("14a.d12"):
        boxes = ["6.14a.d12"]
    also = re.search(r"\(also ([^)]*)\)", why)
    if also:
        boxes += re.findall(r"\d+[a-z0-9]*:\d+", also.group(1))
    rows.append((step["id"], boxes, results.get(step["id"])))

by_box = {}
for sid, boxes, res in rows:
    for box in boxes:
        by_box.setdefault(box, []).append((sid, res))


def key(box):
    m = re.match(r"(\d+)([a-z0-9]*):(\d+)", box)
    if not m:
        return (999, "", 0)
    return (int(m.group(1)), m.group(2), int(m.group(3)))


print("| box | steps (dry-run verdict) |")
print("|---|---|")
for box in sorted(by_box, key=key):
    cells = []
    for sid, res in by_box[box]:
        label = sid.replace("STEPS.", "")
        cells.append(f"{label} {res[0] if res else 'not run'}")
    print(f"| {box} | " + "; ".join(cells) + " |")
print()
print("| step | verdict | exit | last log line |")
print("|---|---|---|---|")
for sid, boxes, res in rows:
    if res:
        print(f"| {sid.replace('STEPS.', '')} | {res[0]} | {res[1]} | {res[2][:100]} |")
    else:
        print(f"| {sid.replace('STEPS.', '')} | not run | | |")
