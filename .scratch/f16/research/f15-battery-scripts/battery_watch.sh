#!/bin/zsh
# Battery pacing for the final battery (owner rule: below 40 % reduce load). Stops the final_v2.sh SHELL (the running step finishes,
# the next one does not start) at <= 40 % and resumes it at >= 55 %. The Mitsuba correction paces itself (--battery-low 40 --battery-high 50).
P=56541; L=/private/tmp/claude-501/-Users-danielsan-Documents-phosphor--claude-worktrees-f15-plan-c38b51/8e77edc0-629c-4d1b-991f-10d7078d966c/scratchpad/battery_watch.log; stopped=0; n=0
while kill -0 $P 2>/dev/null; do
  pct=$(pmset -g batt | grep -oE '[0-9]+%' | tr -d %); amp=$(ioreg -rn AppleSmartBattery | grep '"InstantAmperage"' | grep -oE '[0-9]+$')
  (( amp > 9223372036854775807 )) && ma=-$(( 18446744073709551616 - amp )) 2>/dev/null || ma=$amp
  [[ $ma == -* ]] || ma=$amp
  if (( stopped == 0 && pct <= 40 )); then kill -STOP $P && stopped=1 && echo "$(date +%H:%M:%S) $pct % $ma mA: final_v2 shell STOPPED at the next step boundary" >> $L; fi
  if (( stopped == 1 && pct >= 55 )); then kill -CONT $P && stopped=0 && echo "$(date +%H:%M:%S) $pct % $ma mA: final_v2 shell RESUMED" >> $L; fi
  (( n % 5 == 0 )) && echo "$(date +%H:%M:%S) $pct % $(pmset -g adapter | grep -i watt | tr -d ' ') stopped=$stopped" >> $L
  n=$((n+1)); sleep 60
done
echo "$(date +%H:%M:%S) final_v2 shell gone, watcher ends" >> $L
