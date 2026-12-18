"""Plan-level check of the P2 steps: placeholder expansion and the lock class of every command step (tools/f16_battery.py validate_step)."""
import json
import pathlib
import sys
import types

REPO = pathlib.Path("/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-a8c0c2f81221121a0")
sys.path.insert(0, str(REPO / "tools"))
import f16_battery as fb  # noqa: E402

steps = json.loads((REPO / ".scratch/f16/closure-a7/steps-notes/parts/P2.json").read_text())
ctx = types.SimpleNamespace(phase=str(REPO), out=pathlib.Path("/tmp/p2-lockcheck-out"), root=str(REPO), b="/b", bin="/b/phosphor", debug="/d",
                            marker_root=lambda: pathlib.Path("/m"))
problems = 0
for raw in steps:
    if raw["type"] != "command":
        continue
    try:
        argv = fb.expand_argv(raw["argv"], ctx, step_id="18." + raw["id"], k=1, strict=False, check="/CHK")
        step = types.SimpleNamespace(argv=argv, declared_lock=raw.get("lock"))
        cls = fb.validate_step(step)
        print(f"{raw['id']:34} lock class {cls:9} declared {raw.get('lock')}")
    except Exception as error:  # noqa: BLE001
        problems += 1
        print(f"{raw['id']:34} PROBLEM {type(error).__name__}: {error}")
print(problems, "problems")
sys.exit(1 if problems else 0)
