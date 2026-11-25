#!/usr/bin/env python3
"""F16 ticket 38a: the backend of the guide-capture keys of tools/f16_keys/38a.py (`guide-capture`, `guide-capture@overflow`, ...).

  python3 -I tools/f16_guide_capture_check.py BINARY OUTDIR RIG [--control pre-pack]

The runner (tools/f16_check.py, kind `script`) starts it through tools/f16_guide_capture_check.sh while it holds the GPU lock, so this
file takes no lock.  It runs the renderer once per (arm, signal) of the rig on the F15 lobe-guide fixture of the ticket (specular-grid-sun,
640x360, 64 frames), each run with `--capture-linear-signal S` at frame 63 and `--debug-lobe-guide 64 --debug-lobe-guide-dump OUT/<run>.bin`
(the single lobe-guide check falls on frame 63).  The dump now has a sibling `OUT/<run>.bin.surfaces`: the frame's DI surfaces (W*H records
of 96 bytes), a blit of the buffer the capture kernel reads, so it is independent of that kernel.  The PFM of guide-albedo / -normal /
-material / -emission must equal the readback field by field, bit for bit: an invalid record (word 21 = 0) captures as three zero bit
patterns, otherwise albedo = words 12-14, shading normal = words 8-10, material = (roughness word 7, metallic word 11, occlusion bits
word 22), emission = the three channels of the packed word 23 (emission_pack.h: mantissa * 2^(stored - 21)).

  RIG      meshlet | overflow | apple9 | rt | async | transients
           meshlet     the five signals (guide-albedo, guide-normal, guide-material, guide-emission, resolve-normal); resolve-normal
                       against guide-normal within 2^-10 outside a one-pixel silhouette band
           overflow    the same under forced indexed overflow; the valid count of every run equals the meshlet guide-albedo run's
           apple9      guide-albedo native and under --force-family apple9: byte-identical PFM, identical guide words of the readback
           rt          guide-albedo with --rt on --shadows rt --lighting restir
           async       guide-albedo with --debug-async-compute
           transients  guide-albedo with --debug-graph-transients
  control  pre-pack (rig overflow only): PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack (set in the child environment only) makes the capture
           read the record before the indexed-overflow pack; under forced overflow every pixel is an overflow pixel, so the capture
           must differ from the readback on at least 1 % of the valid pixels in each of guide-albedo, -normal and -material.  The gate is
           "failed" (exit 1) when it does, which is what the runner requires of a control.

Exit status: 0 gate met, 1 gate failed, 2 usage (unknown rig or control, control with another rig, BINARY not a file), 3 invalid run
(a crash of this script, another GPU process, the 270 s budget, a timeout or a signal, an EXIT line that disagrees, fallback pipelines,
no report, forced Apple9 or forced overflow not effective, a lobe-guide line other than the single `frame 63 | PASS`, a malformed PFM
or readback, no valid record).  For the verdicts 0, 1 and 3 the backend writes OUTDIR/summary.json (the runner refuses exit 0 without it).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
from array import array

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_check  # noqa: E402
import gpu_lock  # noqa: E402

EXIT_MET, EXIT_FAILED, EXIT_USAGE, EXIT_INVALID = 0, 1, 2, 3
BUDGET_SECONDS = 270  # below the runner's 300 s: the runner's timeout kills only its direct child, never a renderer of ours
RUN_TIMEOUT_SECONDS = 120
USAGE = "usage: f16_guide_capture_check.py BINARY OUTDIR RIG [--control pre-pack]"

# The fixture of ticket 38a (the command of tools/f15_lobe_guide_overflow_check.sh), without the binary; the arm tokens replace an
# option in place or are appended.  The extent is parsed from its --resolution value.
FIXTURE = ("--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off "
           "--shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise custom --lighting-seed 1 --post "
           "--upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing "
           "--pipeline-sync")

ARMS = {
    "meshlet": [],
    "overflow": ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"],
    "apple9": ["--force-family", "apple9"],
    "rt": ["--rt", "on", "--shadows", "rt", "--lighting", "restir"],
    "async": ["--debug-async-compute"],
    "transients": ["--debug-graph-transients"],
}
GUIDE_SIGNALS = ["guide-albedo", "guide-normal", "guide-material", "guide-emission"]
SIGNALS = GUIDE_SIGNALS + ["resolve-normal"]
RUNS = {
    "meshlet": [("meshlet", s) for s in SIGNALS],
    "overflow": [("meshlet", "guide-albedo")] + [("overflow", s) for s in SIGNALS],
    "apple9": [("meshlet", "guide-albedo"), ("apple9", "guide-albedo")],
    "rt": [("rt", "guide-albedo")],
    "async": [("async", "guide-albedo")],
    "transients": [("transients", "guide-albedo")],
}
CONTROLS = ("pre-pack",)
CONTROL_RUNS = [("overflow", "guide-albedo"), ("overflow", "guide-normal"), ("overflow", "guide-material")]
DIAGNOSTIC = "PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE"

CAPTURE_FRAME = 63
FRAMES = 64
LOBE_GUIDE_EVERY = 64
RESOLVE_NORMAL_BOUND = 2.0 ** -10  # ticket 38a acceptance (a named constant of this ticket, not a decision-12 threshold)
CONTROL_MIN_FRACTION = 0.01  # ticket 38a: the control must fail the equality on at least 1 % of the valid pixels

RECORD_WORDS = 24  # sizeof(GPUDISurface) / 4 (renderer/gpu_types.h)
RECORD_BYTES = RECORD_WORDS * 4
WORD_VALID, WORD_INSTANCE_SLOT, WORD_PAD0, WORD_PAD1 = 21, 19, 22, 23
APPLE9_WORDS = list(range(7, 15)) + [21, 22, 23]  # roughness .. albedo, valid, occlusion, emission: the guide's fields
FIRST_MISMATCHES = 10

EXIT_LINE = re.compile(r"^EXIT (-?\d+)$")
LOBE_GUIDE_LINE = re.compile(r"^LOBE-GUIDE check frame (\d+) \| .*\| PASS\s*$")


class InvalidRun(Exception):
    """A run (or the whole invocation) that is not evidence: exit 3."""


# --- pure functions: the command, the readers and the comparison ---------------------------------------------------------------------

def fixture_extent():
    tokens = FIXTURE.split()
    width, height = tokens[tokens.index("--resolution") + 1].split("x")
    return int(width), int(height)


def run_name(arm, signal):
    return f"{arm}-{signal}"


def build_command(binary, outdir, arm, signal):
    folder = pathlib.Path(outdir)
    name = run_name(arm, signal)
    command = [str(binary)] + f16_check.replace_options(FIXTURE.split(), ARMS[arm])
    return command + ["--capture-linear", str(folder / f"{name}.pfm"), "--capture-linear-frame", str(CAPTURE_FRAME),
                      "--capture-linear-signal", signal, "--debug-lobe-guide", str(LOBE_GUIDE_EVERY),
                      "--debug-lobe-guide-dump", str(folder / f"{name}.bin"), "--report", str(folder / f"{name}.json")]


def unpack_emission(word, channel):
    """emission_pack.h: mantissa (9 bits per channel) * 2^(stored exponent - 12 - 9); exact in float32."""
    return ((word >> (9 * channel)) & 0x1FF) * 2.0 ** ((word >> 27) - 21)


def float_bits(value):
    return int.from_bytes(array("f", [value]).tobytes(), sys.byteorder)


def words_of(data):
    """The bytes as little-endian u32 words."""
    words = array("I")
    words.frombytes(data)
    if sys.byteorder == "big":
        words.byteswap()
    return words


def pfm_header(width, height):
    return f"PF\n{width} {height}\n-1.0\n".encode()


def read_pfm(data, width, height):
    """u32 bit patterns of the RGB floats, top row first (the file stores the bottom row first); ValueError when malformed."""
    header = pfm_header(width, height)
    if not data.startswith(header):
        raise ValueError(f"PFM header is not {header!r}")
    body = data[len(header):]
    if len(body) != width * height * 3 * 4:
        raise ValueError(f"PFM body is {len(body)} bytes, expected {width * height * 3 * 4}")
    bits = words_of(body)
    row = width * 3
    flipped = array("I")
    for y in range(height - 1, -1, -1):
        flipped.extend(bits[y * row:(y + 1) * row])
    return flipped


def read_surfaces(data, width, height):
    if len(data) != width * height * RECORD_BYTES:
        raise ValueError(f"surfaces file is {len(data)} bytes, expected {width * height * RECORD_BYTES}")
    return words_of(data)


def valid_count(words):
    return sum(1 for base in range(WORD_VALID, len(words), RECORD_WORDS) if words[base] != 0)


def expected_bits(signal, words, base):
    """The three bit patterns the capture of `signal` must hold for the record starting at word `base`."""
    if words[base + WORD_VALID] == 0:
        return (0, 0, 0)
    if signal == "guide-albedo":
        return (words[base + 12], words[base + 13], words[base + 14])
    if signal == "guide-normal":
        return (words[base + 8], words[base + 9], words[base + 10])
    if signal == "guide-material":
        return (words[base + 7], words[base + 11], words[base + WORD_PAD0])
    if signal == "guide-emission":
        return tuple(float_bits(unpack_emission(words[base + WORD_PAD1], c)) for c in range(3))
    raise ValueError(f"no guide field for {signal}")


def compare(signal, capture, words, width, height):
    """Bit comparison of one guide capture (top row first) with the readback: valid / mismatches / nonzero / first mismatches."""
    mismatches, nonzero, first = 0, 0, []
    for y in range(height):
        for x in range(width):
            index = y * width + x
            want = expected_bits(signal, words, index * RECORD_WORDS)
            got = (capture[index * 3], capture[index * 3 + 1], capture[index * 3 + 2])
            if want != (0, 0, 0):
                nonzero += 1
            if got != want:
                mismatches += 1
                if len(first) < FIRST_MISMATCHES:
                    first.append([x, y, list(got), list(want)])
    return {"valid": valid_count(words), "mismatches": mismatches, "nonzero": nonzero, "first_mismatches": first}


def silhouette_band(words, width, height):
    """Valid pixels with an 8-neighbour inside the image that is invalid or has another instanceSlot."""
    band = set()
    for y in range(height):
        for x in range(width):
            base = (y * width + x) * RECORD_WORDS
            if words[base + WORD_VALID] == 0:
                continue
            slot = words[base + WORD_INSTANCE_SLOT]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if (dx or dy) and 0 <= nx < width and 0 <= ny < height:
                        other = (ny * width + nx) * RECORD_WORDS
                        if words[other + WORD_VALID] == 0 or words[other + WORD_INSTANCE_SLOT] != slot:
                            band.add((x, y))
    return band


def resolve_normal_error(guide, resolve, words, width, height):
    """max |resolve - guide| over the three channels on the valid pixels minus the band: (max_abs_error, compared, band)."""
    band = silhouette_band(words, width, height)
    guide_f, resolve_f = array("f"), array("f")
    guide_f.frombytes(guide.tobytes())
    resolve_f.frombytes(resolve.tobytes())
    worst, compared = 0.0, 0
    for y in range(height):
        for x in range(width):
            index = y * width + x
            if words[index * RECORD_WORDS + WORD_VALID] == 0 or (x, y) in band:
                continue
            compared += 1
            for c in range(3):
                delta = abs(float(resolve_f[index * 3 + c]) - float(guide_f[index * 3 + c]))
                worst = max(worst, delta if math.isfinite(delta) else math.inf)
    return worst, compared, len(band)


def words_identical(first, second):
    """Number of differing words among the guide words of every record (renderer/gpu_types.h words 7-14 and 21-23)."""
    return sum(1 for base in range(0, len(first), RECORD_WORDS) for w in APPLE9_WORDS if first[base + w] != second[base + w])


# --- one run -------------------------------------------------------------------------------------------------------------------------

def read_report_file(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None


def run_problems(arm, returncode, text, report):
    """Why a run is not a valid capture (empty list = valid)."""
    if returncode is None:
        return [f"the renderer timed out (at most {RUN_TIMEOUT_SECONDS} s per run)"]
    if returncode < 0:
        return [f"killed by signal {-returncode}"]
    problems = []
    exit_lines = [m.group(1) for m in (EXIT_LINE.match(line) for line in text.splitlines()) if m]
    if not exit_lines or int(exit_lines[-1]) != returncode:
        problems.append(f"the last EXIT line ({exit_lines[-1] if exit_lines else 'missing'}) differs from the return code {returncode}")
    if arm == "overflow":
        problems += f16_check.overflow_problems(returncode, text, report, FRAMES)
    elif returncode != 0:
        problems.append(f"return code {returncode}, expected 0")
    draws = f16_check.fallback_draws(text)
    if draws is None or draws > 0:
        problems.append(f"fallback pipelines served (fallback draws {draws}): not the engine's own pipelines")
    if report is None:
        problems.append("no readable report json")
    elif arm == "apple9" and "apple9" not in str((report.get("hardware") or {}).get("effective_capabilities", "")).lower():
        problems.append("hardware.effective_capabilities is not apple9")
    lines = [line for line in text.splitlines() if line.startswith("LOBE-GUIDE check frame")]
    if len(lines) != 1:
        problems.append(f"{len(lines)} LOBE-GUIDE check lines, expected exactly one")
    else:
        match = LOBE_GUIDE_LINE.match(lines[0])
        if not match or int(match.group(1)) != CAPTURE_FRAME:
            problems.append(f"the LOBE-GUIDE line is not `frame {CAPTURE_FRAME} | ... | PASS`: {lines[0][:120]}")
    return problems


def execute_run(binary, outdir, arm, signal, diagnostic, deadline):
    """Runs the renderer once; returns the record of the run (with `problems`) and its data (None when invalid)."""
    name = run_name(arm, signal)
    folder = pathlib.Path(outdir)
    command = build_command(binary, outdir, arm, signal)
    record = {"name": name, "command": command, "returncode": None, "problems": [], "valid": None, "mismatches": None,
              "nonzero": None, "first_mismatches": None, "gpu_allocations": None}
    busy = gpu_lock.running_gpu_processes()
    if busy:
        raise InvalidRun(f"{name}: another GPU process is running ({', '.join(busy)})")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise InvalidRun(f"{name}: the {BUDGET_SECONDS} s budget of the invocation is exhausted")
    environment = dict(os.environ)
    environment.pop(DIAGNOSTIC, None)  # an inherited value must not flip a gate run
    if diagnostic:
        environment[DIAGNOSTIC] = diagnostic
    log = folder / f"{name}.log"
    with log.open("wb") as output:
        try:
            record["returncode"] = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=environment,
                                                  timeout=min(RUN_TIMEOUT_SECONDS, remaining), check=False).returncode
        except subprocess.TimeoutExpired:
            record["returncode"] = None
    text = log.read_text(errors="replace")
    report = read_report_file(folder / f"{name}.json")
    width, height = fixture_extent()
    problems = run_problems(arm, record["returncode"], text, report)
    if report is not None:
        record["gpu_allocations"] = report.get("gpu_allocations")
    data = None
    if not problems:
        try:
            pfm_bytes = (folder / f"{name}.pfm").read_bytes()
            capture = read_pfm(pfm_bytes, width, height)
            words = read_surfaces((folder / f"{name}.bin.surfaces").read_bytes(), width, height)
        except (OSError, ValueError) as error:
            problems.append(f"{type(error).__name__}: {error}")
        else:
            record["valid"] = valid_count(words)
            if record["valid"] == 0:
                problems.append("the readback holds no valid record")
            else:
                data = {"capture": capture, "pfm_bytes": pfm_bytes, "words": words, "signal": signal, "arm": arm}
                if signal in GUIDE_SIGNALS:
                    record.update({k: v for k, v in compare(signal, capture, words, width, height).items() if k != "valid"})
    record["problems"] = problems
    return record, (data if not problems else None)


# --- the verdict ---------------------------------------------------------------------------------------------------------------------

def judge(rig, control, records, data, summary):
    """(verdict, reason) from the valid runs of the rig; fills the cross-run fields of `summary`."""
    width, height = fixture_extent()
    reasons = []

    def resolve_pair(arm):
        guide, resolve = data.get(run_name(arm, "guide-normal")), data.get(run_name(arm, "resolve-normal"))
        error, compared, band = resolve_normal_error(guide["capture"], resolve["capture"], guide["words"], width, height)
        summary["resolve_normal"] = {"max_abs_error": error, "compared": compared, "band": band}
        if compared == 0:
            raise InvalidRun(f"resolve-normal: no valid pixel outside the silhouette band of the {arm} readback")
        if not error <= RESOLVE_NORMAL_BOUND:
            reasons.append(f"{arm}: resolve-normal differs from guide-normal by {error} (bound {RESOLVE_NORMAL_BOUND})")

    if control:
        fractions = {}
        for arm, signal in CONTROL_RUNS:
            record = next(r for r in records if r["name"] == run_name(arm, signal))
            fractions[record["name"]] = record["mismatches"] / record["valid"]
        summary["control_fractions"] = fractions
        if all(f >= CONTROL_MIN_FRACTION for f in fractions.values()):
            return EXIT_FAILED, "the control fails the equality, as it must"
        return EXIT_MET, "the control did not discriminate"

    for record in records:  # every guide run (resolve-normal runs have no guide comparison)
        if record["mismatches"] is not None and record["mismatches"] != 0:
            reasons.append(f"{record['name']}: {record['mismatches']} pixels differ from the readback")
    if rig == "meshlet":
        resolve_pair("meshlet")
    elif rig == "overflow":
        reference = next(r for r in records if r["name"] == "meshlet-guide-albedo")["valid"]
        counts = {r["name"]: r["valid"] for r in records}
        summary["valid_counts"] = counts
        for name, count in counts.items():
            if count != reference:
                reasons.append(f"{name}: {count} valid records, the meshlet run has {reference}")
        resolve_pair("overflow")
    elif rig == "apple9":
        native, forced = data["meshlet-guide-albedo"], data["apple9-guide-albedo"]
        identical = native["pfm_bytes"] == forced["pfm_bytes"]
        differing = words_identical(native["words"], forced["words"])
        summary["apple9"] = {"pfm_identical": identical, "word_mismatches": differing}
        if not identical:
            reasons.append("the Apple9 capture is not byte-identical to the native one")
        if differing:
            reasons.append(f"{differing} guide words of the Apple9 readback differ from the native readback")
    return (EXIT_FAILED if reasons else EXIT_MET), "; ".join(reasons)


def run_rig(binary, outdir, rig, control, summary):
    plan = CONTROL_RUNS if control else RUNS[rig]
    deadline = time.monotonic() + BUDGET_SECONDS
    records, data = [], {}
    for arm, signal in plan:
        record, run_data = execute_run(binary, outdir, arm, signal, control, deadline)
        records.append(record)
        summary["runs"].append(record)
        if record["problems"]:
            raise InvalidRun(f"{record['name']}: " + "; ".join(record["problems"]))
        data[record["name"]] = run_data
    return judge(rig, control, records, data, summary)


def write_summary(outdir, summary):
    (pathlib.Path(outdir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def parse_arguments(argv):
    """(binary, outdir, rig, control) or an error text."""
    arguments = list(argv)
    control = None
    if "--control" in arguments:
        at = arguments.index("--control")
        if at + 1 >= len(arguments):
            return "--control needs a value"
        control = arguments[at + 1]
        del arguments[at:at + 2]
    if len(arguments) != 3:
        return "expected BINARY OUTDIR RIG"
    binary, outdir, rig = arguments
    if rig not in RUNS:
        return f"unknown rig {rig!r} (one of {', '.join(RUNS)})"
    if control is not None and control not in CONTROLS:
        return f"unknown control {control!r} (pre-pack)"
    if control is not None and rig != "overflow":
        return "the control pre-pack is defined for the rig overflow only"
    if not pathlib.Path(binary).is_file():
        return f"BINARY {binary!r} is not a file"
    return binary, outdir, rig, control


def main(argv=None):
    parsed = parse_arguments(sys.argv[1:] if argv is None else argv)
    if isinstance(parsed, str):
        print(f"{USAGE}\nerror: {parsed}", file=sys.stderr)
        return EXIT_USAGE
    binary, outdir, rig, control = parsed
    summary = {"rig": rig, "control": control, "exit": EXIT_INVALID, "reason": "", "runs": [], "resolve_normal": None,
               "valid_counts": None, "apple9": None, "control_fractions": None}
    try:
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        verdict, reason = run_rig(binary, outdir, rig, control, summary)
    except Exception as error:  # noqa: BLE001 - ANY failure of this script is an invalid run, never a failed gate (exit 1)
        verdict, reason = EXIT_INVALID, str(error) if isinstance(error, InvalidRun) else f"{type(error).__name__}: {error}"
        print(f"guide-capture rig {rig}: invalid run: {reason}", file=sys.stderr)
    summary["exit"], summary["reason"] = verdict, reason
    try:
        write_summary(outdir, summary)
    except OSError as error:
        print(f"guide-capture rig {rig}: cannot write summary.json: {error}", file=sys.stderr)
        verdict = EXIT_INVALID
    name = {EXIT_MET: "gate met", EXIT_FAILED: "gate failed", EXIT_INVALID: "invalid run"}[verdict]
    print(f"guide-capture rig {rig}{' control ' + control if control else ''}: {name}" + (f": {reason}" if reason else ""))
    return verdict


if __name__ == "__main__":
    sys.exit(main())
