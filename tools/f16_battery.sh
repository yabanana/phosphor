#!/bin/zsh
# F16 ticket 46 (brief 46a): the final battery of phase F16 -- the zsh entry of tools/f16_battery.py (the ticket's `zsh tools/f16_battery.sh build/f16-final`).
#
#   zsh tools/f16_battery.sh OUT [--from N] [--row N ...] [--manifest DIR] [--repo DIR]     OUT = the battery folder (build/f16-final)
#
# Starts GPU processes: the orchestrator's only (never a writer's, never a test's); tools/f16_gpu_process_set.json matches this file on ANY
# invocation.  caffeinate -dims keeps the display on for the whole battery (CLAUDE.md OPT-0 traps: the display must stay on).  There is no plan
# path through this shell: `python3 -I tools/f16_battery.py plan OUT` prints the plan and writes nothing.
emulate -L zsh
ROOT=${0:A:h:h}
exec caffeinate -dims python3 -I $ROOT/tools/f16_battery.py run "$@"
