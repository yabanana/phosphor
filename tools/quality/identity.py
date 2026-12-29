"""Audit the recorded ticket 07 identity chain and its last two captures offline."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import equivalence as eq

MANIFEST = ".scratch/refactoring/baseline/manifest.json"
COUNTERS = ("passes", "render_passes", "memoryless", "barriers", "dram_bytes", "heap_bytes")
LAYERS = {"MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION"}
# Independent inventory of refactor_identity.py at 965c269e. Never execute a producer
# from the inspected revision. An omission on both sides must still be observable.
PAIRS = (*[f"bench{i}" for i in range(1, 9)], "subsurface-thin-gi-back", "base-grid-sun",
         "transmission-thin-volume", "terrain", "oit-planes-4-light")
SINGLES = ("async-compute", "resize", "meshlet-overflow")
# --debug-meshlets 1 checks every presented frame, including warm-up. Only the frames
# of BenchmarkRecorder::measured contribute to overflow_frames (Engine::onSceneCounters).
OVERFLOW_CHECKS = 30 + 1
LINEAR = ("cornell-clustered-ssr", "cornell-restir", "grid-sky", "manylights-restir", "sponza-d2")
OUTPUTS = ({f"{case}/{name}" for case in PAIRS + SINGLES for name in ("graph.dot", "report.json")}
           | {f"{case}/sequence/frame-{frame:06}.png" for case in PAIRS for frame in (0, 31)}
           | {f"{case}/frame.png" for case in SINGLES}
           | {f"f16/{case}.{ext}" for case in LINEAR for ext in ("json", "pfm", "png")})


def add_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="ticket 07 manifest.json")
    source.add_argument("--manifest-rev", help="read the committed manifest from this Git revision")
    parser.add_argument("--commit", required=True, help="expected last captured commit (independent of the manifest)")
    parser.add_argument("--parent", help="expected preceding captured commit")
    parser.add_argument("--changed", action="append", default=[], metavar="NAME",
                        help="authorized change in the last link (repeat once per file)")
    for side in ("before", "after"):
        parser.add_argument("--" + side, type=Path, help="refactor_identity.py run directory")
        parser.add_argument("--" + side + "-binary", type=Path,
                            help="archived phosphor with adjacent shaders/phosphor.metallib")


def _git(*args):
    result = subprocess.run(["git", "--no-replace-objects", *args], capture_output=True, text=True,
                            env=dict(os.environ, GIT_NO_LAZY_FETCH="1"), timeout=30)
    if result.returncode:
        raise ValueError(f"Cannot read local Git evidence ({args[0]})")
    return result.stdout.strip()


def _commit(ref):
    return _git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")


def _require(condition, message):
    if not condition:
        raise eq.Failure(message)


def _regular(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Expected nonempty regular file: {path}")
    return path


def _validate_link(link, index):
    if not isinstance(link, dict) or not isinstance(link.get("files"), dict):
        raise ValueError(f"Malformed link {index}")
    for key in ("commit", "parent"):
        if not isinstance(link[key], str) or not re.fullmatch("[0-9a-f]{40}", link[key]):
            raise ValueError(f"Expected full Git {key} at link {index}")
    layers = link["layers"]
    if (not all(isinstance(link[k], str) and link[k].strip() for k in ("ticket", "build"))
            or not isinstance(layers, dict) or layers.keys() - LAYERS
            or not all(isinstance(v, str) for v in layers.values())):
        raise ValueError(f"Malformed metadata at link {index}")
    files = link["files"]
    delta = files.keys() ^ OUTPUTS
    if delta:
        raise eq.Failure(f"Missing or unexpected output at link {index}: {min(delta)}")
    for name, value in files.items():
        if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
            raise ValueError(f"Invalid digest at link {index}: {name}")
    return files


def _links(args, result):
    if args.manifest:
        raw = _regular(args.manifest).read_text(encoding="utf-8")
        head = None
    else:
        head = _commit(args.manifest_rev)
        raw = _git("cat-file", "blob", f"{head}:{MANIFEST}")
        result["manifest_revision"] = head
    links = json.loads(raw, object_pairs_hook=eq._unique, parse_constant=eq._number, parse_float=eq._number)
    if not isinstance(links, list) or not links:
        raise ValueError("Expected a nonempty manifest")
    previous = None
    commits = []
    for index, link in enumerate(links, 1):
        files = _validate_link(link, index)
        changed = []
        if previous:
            _require(link["parent"] == previous["commit"], f"Wrong parent at link {index}")
            _require(all(previous[k] == link[k] for k in ("layers", "build")), f"Build or layers changed at link {index}")
            changed = sorted(name for name in OUTPUTS if files[name] != previous["files"][name])
        _require(changed == link["changed"], f"Declared changes disagree with digests at link {index}")
        commits.append(link["commit"])
        previous = link

    last = links[-1]
    result.update(commit=last["commit"], parent=last["parent"])
    _require(last["commit"] == _commit(args.commit), "Unexpected last commit")
    if args.parent:
        _require(last["parent"] == _commit(args.parent), "Unexpected last parent")
    _require(sorted(args.changed) == last["changed"], "Last changes differ from explicit --changed authorizations")

    # A link's parent is the last captured commit. Only intervening first-parent
    # commits outside src and shaders (e.g. freezing the manifest) may be skipped.
    first = links[0]
    parents = _git("rev-list", "--parents", "-1", first["commit"]).split()
    _require(parents[1:2] == [first["parent"]], "Incorrect first link parent")
    history = ("rev-list", "--first-parent", head or last["commit"], "^" + first["parent"])
    chain = _git(*history).splitlines()
    recorded = set(commits)
    _require([s for s in reversed(chain) if s in recorded] == commits, "Broken Git first-parent commit chain")
    missing = set(_git(*history, "--", "src", "shaders").splitlines()) - recorded
    if missing:
        raise eq.Failure(f"Missing link for source or shader commit {min(missing)}")
    result["metrics"].update(links=len(links), files_per_link=len(OUTPUTS), changed=len(last["changed"]))
    return links


def _arguments(case, folder):
    materials = {
        "subsurface-thin-gi-back": "--rt on --lighting restir --gi ddgi --reflections ssr --lighting-denoise custom",
        "base-grid-sun": "--reflections ssr --lighting-denoise custom",
        "transmission-thin-volume": "--rt on --reflections rt",
        "terrain": "--reflections ssr --lighting-denoise custom",
        "oit-planes-4-light": "--rt on --shadows rt --lighting clustered --transparency on",
    }
    singles = {
        "meshlet-overflow": "7 --inject-input --geometry-path mesh --meshlet-cull two-phase --debug-meshlets 1 "
                            "--debug-meshlets-corrupt count --no-pipeline-archive",
        "async-compute": "3 --debug-async-compute",
        "resize": "3 --resize-every 10",
    }
    bench = singles.get(case, case.removeprefix("bench"))
    if case in materials:
        name = "oit-planes-4/light=1" if case == "oit-planes-4-light" else case
        bench = f"2 --material-scenario {name} --render-path visibility --geometry-path mesh {materials[case]}"
    args = ["--scene", "procedural", "--bench", *bench.split(), "--no-ui", "--fixed-timestep", "--pipeline-sync",
            "--report", str(folder / "report.json"), "--dump-graph", str(folder / "graph.dot")]
    if case in PAIRS:
        return args + ["--warmup", "0", "--frames", "32", "--capture-sequence", str(folder / "sequence"),
                       "--capture-every", "31", "--frame-trace", str(folder / "trace.csv")]
    return args + ["--warmup", "30", "--frames", "1", "--capture", str(folder / "frame.png")]


def _status(log, link, expected=0, wrapper=False):
    record = eq._read(_regular(Path(str(log) + ".status.json")))
    fields = dict(returncode=expected, signal=None, expected_exit=expected, timed_out=False, passed=True, failures=[],
                  exit_marker=None if wrapper else expected, commit=link["commit"])
    for key, value in fields.items():
        _require(type(record[key]) is type(value) and record[key] == value, f"{log}: contradictory {key}")
    _require(record["tracked_patch_sha256"] == sha256(b"").hexdigest() and record["untracked_sources"] == {},
             f"{log}: capture from a modified working tree")
    _require(all(record["validation_env"][k] == link["layers"].get(k) for k in LAYERS), f"{log}: wrong layers")
    command = record["command"]
    if not isinstance(command, list) or not command or not all(isinstance(s, str) and s for s in command):
        raise ValueError(f"{log}: invalid command")
    return record


def _overflow(path, lines):
    # Count corruption on the mesh-forward path sets capacity to zero.
    # A second reason on the same FAIL line is an independent failure.
    diagnostics = [s for s in lines if s.startswith("MESHLETS ")]
    summary = f"MESHLETS checks {OVERFLOW_CHECKS} | failures {OVERFLOW_CHECKS} | FAIL"
    _require(len(diagnostics) == OVERFLOW_CHECKS + 1 and diagnostics[-1] == summary,
             f"{path}: expected meshlet overflow on every checked frame")
    for index, line in enumerate(diagnostics[:-1]):
        pattern = (rf"MESHLETS frame {index} \| history (?:in)?valid \(generation [0-9]+, last reset: [a-z ]+\) "
                   r"\| candidates 0 \| ambiguous A 0 B 0 \| occluded B 0 \| FAIL "
                   r"\| overflow: overflow 1 gate 1 \(capacity 0\); *")
        _require(re.fullmatch(pattern, line), f"{path}: expected meshlet overflow only on frame {index}")


def _log(path, expected=0):
    lines = _regular(path).read_text(encoding="utf-8").splitlines()
    markers = [line for line in lines if line.startswith("EXIT")]
    _require(markers == [f"EXIT {expected}"] and lines[-1] == markers[0], f"{path}: missing or contradictory EXIT")
    _require(not re.search(r"failed assertion|\[ERROR\]|GPU timeout|command buffers failed|"
                           r"(?:Metal|Shader) Validation Error|\berror:", "\n".join(lines)), f"{path}: error in log")
    if expected:
        _overflow(path, lines)
        lines = [s for s in lines if not s.startswith("MESHLETS ")]
    _require(not re.search(r"\bFAIL(?:ED)?\b", "\n".join(lines)), f"{path}: failure in log")


def _trace(path):
    with _regular(path).open(newline="", encoding="utf-8") as file:
        frames = [(int(r["index"]), int(r["flags"])) for r in csv.DictReader(file) if r["kind"] == "frame"]
    _require([i for i, _ in frames] == list(range(32)) and all(0 <= f < 2**32 for _, f in frames),
             f"{path}: expected 32 ordered frames")
    _require(frames[0][1] & 4 and not frames[31][1] & 4, f"{path}: expected compiled frame 0 and cached frame 31")


def _report(path, case, evidence):
    report = eq._read(path)
    if case == "meshlet-overflow":
        # The one expected negative control is corroborated by the raw process log.
        for key, expected in (("checks", OVERFLOW_CHECKS), ("check_failures", OVERFLOW_CHECKS), ("overflow_frames", 1)):
            value = report["meshlets"][key]
            _require(type(value) is int and value == expected, f"{path}: expected meshlets.{key} = {expected}")
        report["meshlets"]["check_failures"] = 0
    eq._report(report, evidence)
    _require(report["frames"] == (32 if case in PAIRS else 1), f"{path}: wrong frame count")
    values = {"gpu_allocations": report["gpu_allocations"]}
    for name in COUNTERS:
        count = report["graph"][name]
        if type(count) is not int or count < 0:
            raise ValueError(f"{path}: invalid graph.{name}")
        values["graph." + name] = count
    names = [unit["name"] for unit in report.get("passes", [])]
    if not all(isinstance(n, str) and n for n in names) or bool(names) != report["gpu_timing"]:
        raise ValueError(f"{path}: invalid timed units")
    values["timed units"] = names
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _hash(path):
    value = sha256()
    with _regular(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _outputs(root, link):
    contexts = {}
    for name, digest in sorted(link["files"].items()):
        path = _regular(root / name)
        case = name.split("/")[0]
        if path.suffix == ".json":
            evidence = {}
            actual = _report(path, case, evidence)
            contexts[name] = evidence["context"]
        else:
            actual = _hash(path)
        _require(actual == digest, f"{path}: digest differs from frozen link")
        if path.suffix == ".png":
            eq._image(path, {}).close()
            if case in PAIRS:
                sidecar = eq._sidecar(path, {"protocol": {"command": []}})
                if sidecar is None:
                    raise ValueError(f"Missing frame metadata for {name}")
                contexts[name] = sidecar
        elif path.suffix == ".pfm":
            with path.open("rb") as stream:
                header = re.match(rb"PF\n([1-9]\d*) ([1-9]\d*)\n-1\.0\n", stream.read(64))
            _require(header and path.stat().st_size == header.end() + 12 * int(header[1]) * int(header[2]),
                     f"{name}: invalid PFM")
    return contexts


def _inventory(root, seen):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a capture directory: {root}")
    names = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlink in capture: {path}")
        if path.is_dir():
            continue
        stat = _regular(path).stat()
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            raise ValueError(f"Expected distinct capture files: {path}")
        seen.add(key)
        name = path.relative_to(root).as_posix()
        if path.suffix in (".pfm", ".png", ".dot") or (path.suffix == ".json" and
                                                       (name in OUTPUTS or "schema_version" in eq._read(path))):
            names.add(name)
    if names != OUTPUTS:
        raise eq.Failure(f"{root}: missing or unexpected capture {min(names ^ OUTPUTS)}")


def _capture(root, binary, link, seen, result):
    _inventory(root, seen)
    info = eq._read(root / "run.json")
    for key in ("commit", "build", "layers"):
        _require(info[key] == link[key], f"{root}/run.json: {key} disagrees with frozen link")

    # The F16 wrapper records the original build and output directories. Treat
    # every path inside a record as data only, including after an archive move.
    wrapper = _status(root / "f16.log", link, wrapper=True)
    command = wrapper["command"]
    _require(len(command) == 4 and command[0] == "zsh" and Path(command[1]).name == "f16_exact.sh"
             and Path(command[3]).name == "f16", "Unexpected F16 wrapper command")
    build, original = Path(command[2]), Path(command[3]).parent
    app, library = str(build / "phosphor"), str(build / "shaders/phosphor.metallib")
    artifacts = None
    for case in PAIRS + SINGLES:
        log = root / case / "log.txt"
        expected = int(case == "meshlet-overflow")
        record = _status(log, link, expected)
        _require(record["command"] == [app, *_arguments(case, original / case)], f"{case}: wrong command")
        if artifacts is None:
            artifacts = record["artifacts"]
            if (not isinstance(artifacts, dict) or set(artifacts) != {app, library}
                    or not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in artifacts.values())):
                raise ValueError(f"{case}: missing or invalid binary or metallib digest")
        _require(record["artifacts"] == artifacts and record["binary_sha256"] == artifacts[app],
                 f"{case}: inconsistent binary or metallib")
        _log(log, expected)
        if case in PAIRS:
            _trace(root / case / "trace.csv")
    summary = _regular(root / "f16.log").read_text(encoding="utf-8").splitlines()
    _require(len(summary) == len(LINEAR), "Missing or unexpected F16 summary lines")
    for case in LINEAR:
        _log(root / "f16" / f"{case}.log")
        pattern = re.escape(case) + r" ok [0-9]+ validation-or-error lines; EXIT 0"
        _require(any(re.fullmatch(pattern, s) for s in summary), f"Missing F16 completion for {case}")
    contexts = _outputs(root, link)
    result["metrics"]["captures"] += 1
    if binary:
        metallib = binary.parent / "shaders/phosphor.metallib"
        _require(_hash(binary) == artifacts[app] and _hash(metallib) == artifacts[library],
                 f"{root}: archived binary or metallib differs from run evidence")
        result["metrics"]["binaries"] += 1
    result.setdefault("runs", []).append(dict(commit=link["commit"], binary_sha256=artifacts[app],
                                              metallib_sha256=artifacts[library]))
    return contexts


def run(args):
    result = dict(status="pass", scope="ticket 07 chain and last pair only, F16 child binaries inferred from wrapper",
                  findings=[], metrics=dict(links=0, captures=0, binaries=0))
    path = args.manifest or MANIFEST
    try:
        links = _links(args, result)
        if len(links) < 2:
            raise ValueError("Need two links for the capture comparison")
        seen, contexts = set(), []
        pairs = ((args.before, args.before_binary, links[-2]), (args.after, args.after_binary, links[-1]))
        for root, binary, link in pairs:
            if root:
                path = root
                contexts.append(_capture(root, binary, link, seen, result))
        if len(contexts) != 2:
            raise ValueError("Chain only or partial evidence: supply both --before and --after capture directories")
        for name in contexts[0]:
            _require(contexts[0][name] == contexts[1][name], f"{name}: context or frame metadata changed")
        if result["metrics"]["binaries"] != 2:
            raise ValueError("Supply both archived binaries and their metallibs to verify recorded digests")
    except (eq.Failure, ValueError, OSError, TypeError, KeyError, IndexError, ImportError, RecursionError,
            OverflowError, csv.Error, subprocess.TimeoutExpired) as error:
        result["status"] = "fail" if isinstance(error, eq.Failure) else "incomplete"
        result["findings"].append(dict(rule="identity." + result["status"], path=str(path),
                                       line=getattr(error, "lineno", 1) or 1, severity="error", message=str(error)))
    return result
