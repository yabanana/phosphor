"""Runner keys of F17 ticket 09a: none. The runner has no gate of its own, and a key needs a gate.

A key module defines KEYS = {"<name>": spec}; tools/f17_registry.py loads every tools/f17_keys/*.py and tools/f17_check.py
validates each spec (validate_spec) and the set (validate_registry). The spec fields:

  gate           str, required: the id of the ticket gate this key serves.
  owner          str, required: the ticket id of the module.
  argv           list of str, required: the application arguments after the binary. It never holds --capture-linear,
                 --capture-linear-sequence, --capture or --report (the runner adds them from `outputs`), and no option twice.
                 With output linear or sequence it holds --resolution WxH; with linear also --capture-linear-frame.
                 A key whose name ends in @apple9 holds --force-family apple9. The text {FOLDER} in any element is replaced
                 by the folder of that run (OUT/<key> or OUT/<key>/control-<control>).
  outputs        list, required, may be empty: a subset of "linear" (--capture-linear F/engine.pfm), "png" (--capture
                 F/engine.png), "report" (--report F/report.json), "sequence" (--capture-linear-sequence F/sequence).
                 "linear" and "sequence" exclude each other. The log F/log.txt is always kept.
  sequence_frames  int >= 1: required with output "sequence" (the number of frame files the run writes), refused without it.
  controls       dict, optional: {control name: C}, the name matching [a-z0-9-]+. C is a list of extra arguments (a capture
                 control: one more run whose capture the evaluator judges) or {"argv": [...], "expect_exit": n, "expect_regex":
                 "..."} with n != 0 (a process control: one more run judged by its exit status; expect_regex optional).
                 The tokens replace the values of an option already in argv, else they are appended.
  cpu_controls   bool, optional: true states that the evaluator returns controls it computes from the captured data.
  needs          list of key names, optional: keys whose folders the evaluator reads (captured first).
  numpy          bool, optional: true states that the evaluator imports numpy.
  timeout        int seconds > 0, optional: per process, default 300.
  evaluate       callable, required: evaluate(context, name, spec, folder) -> {"pass": bool, "reason"?, "metrics"?,
                 "controls"?: {name: {"fails_gate": bool}}}. context holds out, binary, repo, variant, thresholds.

A key has no threshold field: a threshold lives in the gate object of its ticket. A key with no control and cpu_controls
false is refused.
"""

KEYS = {}
