#!/usr/bin/env python3
"""F16 closure round (attempt 7, decision D1): API + shader validation of the renderer processes of a script-key backend.

  python3 -I tools/f16_backend_validation.py --backend pyramid|depth-copy --binary BIN --out DIR [--rig RIG ...] [--timeout S] [--dry-run]

The PYR-1 keys (`pyr-checker@*`, tools/f16_keys/23.py) and the depth-copy keys (tools/f16_keys/23b.py) are `script` keys: their backends
(tools/f16_pyramid_check.py, tools/f16_depth_copy_check.py) start the renderer themselves and set no validation environment, and
`tools/f16_check.py --validate` passes its environment only to captures and self-checks (boxes 23:182 and 23b:149).  This tool runs
EXACTLY the renderer commands of the backend (its own builders: f16_pyramid_check.rig_commands, f16_depth_copy_check.build_command), one
after the other, each with f16_check.VALIDATE_ENV (MTL_DEBUG_LAYER=1, MTL_SHADER_VALIDATION=1, nslog warnings, shader validation on
stderr) and with the two flags decision D1 requires of every shader-validated run (--no-pipeline-archive appended when absent,
--pipeline-sync, which both fixtures already carry).  It judges no image: per process the exit status (1 for a forced-overflow command,
`--debug-meshlets-corrupt count`, 0 otherwise), the `EXIT <code>` line, and the Metal messages of its log through the shared allowlist
(tools/f16_collect.py collect_metal; under the forced overflow the MESHLETS lines and `EXIT 1` are not messages, as
f16_check.validation_problems has it).

It starts GPU processes and takes no lock: the battery wraps it in tools/gpu_lock.py (`{LOCK}`).  Output: one folder per process under
OUT/<rig>/logs/ (engine.log, metal.json when a message remains), the backend's own capture files under OUT/<rig>/, and one line per
process `<rig> <arm>/<capture>: exit N, messages M` plus the summary line
`backend validation: <backend>: P processes, M messages, F runs with an unexpected exit`.
Exit status: 0 every process met its exit with 0 messages, 1 otherwise, 2 usage.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import f16_collect  # noqa: E402

BACKENDS = ("pyramid", "depth-copy")
FLAGS = ("--no-pipeline-archive", "--pipeline-sync")   # decision D1 (tools/f16_battery.py SHADER_VALIDATION_FLAGS)
DEFAULT_TIMEOUT = 600
EXIT_LINE = re.compile(r"^EXIT (-?\d+)$", re.M)


def _module(backend):
    if backend == "pyramid":
        import f16_pyramid_check
        return f16_pyramid_check
    import f16_depth_copy_check
    return f16_depth_copy_check


def rigs_of(backend):
    return list(_module(backend).RIGS)


def with_flags(command):
    """The command with every flag of FLAGS present (an absent one is appended, before nothing else moves)."""
    return [*command, *(flag for flag in FLAGS if flag not in command)]


def commands(backend, binary, out, rig, sponza=None):
    """[(label, argv)] of one rig: the backend's own renderer commands, each with the D1 flags."""
    module = _module(backend)
    folder = pathlib.Path(out) / rig
    if backend == "pyramid":
        return [(f"{arm}/{capture}", with_flags(argv)) for arm, capture, argv in module.rig_commands(binary, folder, rig)]
    return [("fixture/depth-copy", with_flags(module.build_command(binary, folder, rig, None, sponza or module.sponza_path())))]


def expected_exit(argv):
    return 1 if "--debug-meshlets-corrupt" in argv else 0


def messages(folder, log, overflow):
    """The Metal messages of one log (f16_check.validation_problems' filter, f16_collect's allowlist): the unmatched count."""
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
    if overflow:
        lines = [line for line in lines if not line.startswith("MESHLETS") and line != "EXIT 1"]
    filtered = folder / "validate-log.txt"
    filtered.write_text("\n".join(lines) + "\n")
    found = f16_collect.collect_metal(folder, {"log_path": str(filtered)})
    return found["unmatched_count"] if found else 0


def run_process(argv, log, timeout):
    env = dict(os.environ, **f16_check.VALIDATE_ENV)
    with open(log, "wb") as output:
        try:
            return subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, env=env, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            return None


def main(argv=None, runner=run_process):
    parser = argparse.ArgumentParser(prog="f16_backend_validation.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rig", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--sponza", help="the Sponza glTF of the depth-copy fixture (default: the backend's own rule)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return 2 if error.code else 0
    known = rigs_of(args.backend)
    unknown = [rig for rig in args.rig if rig not in known]
    if unknown:
        print(f"f16_backend_validation: unknown rig(s) {unknown} of {args.backend} (known: {' '.join(known)})", file=sys.stderr)
        return 2
    out = pathlib.Path(args.out).resolve()
    total = failed = count = 0
    for rig in args.rig or known:
        for index, (label, command) in enumerate(commands(args.backend, args.binary, out, rig, args.sponza), start=1):
            if args.dry_run:
                print(" ".join(command))
                continue
            folder = out / rig / "logs" / f"{index:03d}-{label.replace('/', '-')}"
            folder.mkdir(parents=True, exist_ok=False)
            log = folder / "engine.log"
            (out / rig / label.split("/")[0]).mkdir(parents=True, exist_ok=True)   # the backends write their files into the arm folder
            code = runner(command, log, args.timeout)
            text = log.read_text(errors="replace") if log.is_file() else ""
            exit_lines = EXIT_LINE.findall(text)
            want = expected_exit(command)
            ok = code == want and bool(exit_lines) and int(exit_lines[-1]) == want
            found = messages(folder, log, want == 1)
            total += 1
            count += found
            failed += 0 if ok else 1
            print(f"{rig} {label}: exit {code}{'' if ok else f' (expected {want})'}, messages {found}")
    if args.dry_run:
        return 0
    print(f"backend validation: {args.backend}: {total} processes, {count} messages, {failed} runs with an unexpected exit")
    return 0 if total and not count and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
