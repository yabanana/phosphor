"""Compare recorded Phosphor results offline. A pass covers the checked fields and pixels only."""

from decimal import Decimal
import json
import math
from pathlib import Path
import re


def add_arguments(parser):
    parser.add_argument("--ticket", help="journal a failed comparison and preserve the first failing pair")
    parser.add_argument("--head", help="exact candidate commit, required with --ticket")
    for side in ("before", "after"):
        parser.add_argument("--" + side, type=Path, required=True,
                            help="BenchReport JSON, PNG or directory with report.json, record.json and/or PNGs")
    parser.add_argument("--field", action="append", default=[], metavar="PATH[=ATOL]",
                        help="additional report scalar, e.g. meshlets.drawn_a.p50=0.1 (repeatable, exact by default)")
    parser.add_argument("--pixel-tolerance", type=int, help="maximum absolute channel difference in PNGs (default 0)")


class Failure(Exception):
    """The supplied evidence demonstrates a failed run or a difference."""


def _number(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite number {text}")
    return number


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = value
    return result


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_number, parse_float=_number,
                      object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _value(data, field):
    for part in field.split("."):
        if not isinstance(data, dict) or part not in data:
            raise ValueError(f"Missing field {field}")
        data = data[part]
    if type(data) not in (str, bool, int, float):
        raise ValueError(f"Expected scalar {field}")
    return data


def _context(report):
    context = {}
    for field in ("schema_version", "width", "height", "frames"):
        n = _value(report, field)
        if type(n) is not int or n <= 0:
            raise ValueError(f"Expected positive integer {field}")
        context[field] = n
    for field in ("ui", "vsync", "gpu_timing", "gpu_timing_unfused"):
        context[field] = _value(report, field)
        if type(context[field]) is not bool:
            raise ValueError(f"Expected boolean {field}")
    version = report["schema_version"]
    labels = ["bench", "device"]
    if version >= 6:
        labels += ["hardware.physical_device", "hardware.physical_family", "hardware.effective_capabilities",
                   "hardware.preset"]
    if version >= 7:
        labels += ["rendering.path", "rendering.upscaler_effective"]
    for field in labels:
        context[field] = _value(report, field)
        # The renderer names a preset only in a gate scenario. An empty name is an answer, a missing one is not.
        if not isinstance(context[field], str) or not (context[field].strip() or field == "hardware.preset"):
            raise ValueError(f"Expected nonempty string {field}")
    return context


def _report(report, evidence):
    """Compare active paths and coverage, then require zero failures independently on each side."""
    context = _context(report)
    modes = {"asset", "offscreen", "views", "tonemap", "post", "specular_ms", "path", "hiz_effective",
             "mode", "seed", "denoise_effective", "transmission_effective", "pass_present", "effective",
             "requested", "enabled", "present", "checks", "guide_checks", "frames_in_flight",
             "input_width_last", "input_height_last", "material_binning_requested", "auto_exposure"}
    checks = {"gpu_allocations": _value(report, "gpu_allocations")}
    for section, values in report.items():
        if not isinstance(values, dict):
            continue
        for key in values.keys() & modes:
            name = f"{section}.{key}"
            context[name] = _value(report, name)
        for key, value in values.items():
            if key in ("failures", "reloadFailures") or key.endswith("_failures"):
                checks[f"{section}.{key}"] = value
    evidence.update(context=context, checks=checks)
    for name, count in checks.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"Invalid count for {name}")
        if count:
            raise Failure(f"{name} = {count}, expected 0")


def _record(path, record):
    expected = dict(returncode=0, signal=None, exit_marker=0, expected_exit=0, timed_out=False, passed=True, failures=[])
    if record.get("schema") != "f16-run-record/1" or not expected.keys() <= record.keys():
        raise ValueError("Missing or unsupported run_checked evidence")
    for key, value in expected.items():
        if type(record[key]) is not type(value) or record[key] != value:
            raise Failure(f"Unsuccessful run: {key} = {record[key]!r}, expected {value!r}")
    for key, length in (("commit", 40), ("binary_sha256", 64), ("tracked_patch_sha256", 64)):
        if not re.fullmatch(r"[a-f0-9]{%d}" % length, str(record.get(key))):
            raise ValueError(f"Missing or invalid {key}")
    markers = re.findall(r"^EXIT (\d+)$", (path / "log.txt").read_text(errors="replace"), re.MULTILINE)
    if not markers or markers[-1] != "0":
        raise ValueError("log.txt does not corroborate EXIT 0")
    if not isinstance(record.get("fingerprint"), dict) or not record["fingerprint"]:
        raise ValueError("Missing environment fingerprint")
    if not isinstance(record.get("env_delta"), dict):
        raise ValueError("Missing run environment")


def _protocol(path, record, images):
    _record(path, record)
    command = record.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(s, str) for s in command):
        raise ValueError("Invalid run_checked command")
    # Only output locations and per-run lock bookkeeping may change across captures.
    args = command[1:]
    for flag in ("--report", "--capture", "--capture-sequence"):
        if flag in args:
            i = args.index(flag) + 1
            if i == len(args) or args.count(flag) != 1:
                raise ValueError(f"Invalid {flag} in command")
            if flag == "--report" and Path(args[i]).name != "report.json":
                raise ValueError("Expected a recorded report.json")
            if flag == "--capture" and {Path(args[i]).name} != images.keys():
                raise ValueError("Expected exactly the recorded PNG")
            args[i] = "<output>"
    if ("--report" in args) != (path / "report.json").is_file():
        raise ValueError("Recorded command and report.json disagree")
    if "--capture-sequence" in args:
        _sequence(args, images)
    elif images and "--capture" not in args:
        raise ValueError("PNGs do not belong to recorded command")
    env = {k: v for k, v in record["env_delta"].items() if not k.startswith("F16_HEAVY_LOCK_")}
    return dict(command=args, fingerprint=record["fingerprint"], env_delta=env)


def _count(args, option, default=0):
    if option not in args:
        return default
    i = args.index(option) + 1
    if args.count(option) != 1 or i == len(args) or not args[i].isdecimal():
        raise ValueError(f"Invalid {option} in recorded command")
    return int(args[i])


def _sequence(args, images):
    # Engine::frame records complete sample groups, including the warm-up.
    frames = _count(args, "--frames")
    total = frames + _count(args, "--warmup", 120)
    samples = _count(args, "--settled-reference", 1)
    step = _count(args, "--capture-every", 1)
    if not frames or not samples or not step or not images:
        raise ValueError("No complete recorded sequence")
    expected = range(0, total // samples, step)
    if len(images) != len(expected):
        raise ValueError(f"Expected {len(expected)} captures, found {len(images)}")
    for index in expected:
        name = f"frame-{index:06d}.png"
        if name not in images or not images[name].with_suffix(".json").is_file():
            raise ValueError(f"Missing {name} or its metadata")


def _files(path):
    if path.name == "record.json" and path.is_file():
        path = path.parent
    if path.is_dir():
        return {p.name: p for p in path.iterdir() if p.name in ("record.json", "report.json") or p.suffix.lower() == ".png"}
    if path.suffix.lower() == ".png":
        return {"image": path}
    if path.suffix.lower() == ".json":
        return {"report.json": path}
    raise ValueError("Expected a run directory, JSON report or PNG")


def _identities(files):
    # Compare physical files after expanding run directories. Hard links share an inode.
    return {(st.st_dev, st.st_ino) for st in map(Path.stat, files.values())}


def _inputs(files, evidence):
    record_path = files.get("record.json")
    report = files.get("report.json")
    images = {k: v for k, v in files.items() if k not in ("record.json", "report.json")}
    if record_path:
        record = _read(record_path)
        for key in ("commit", "binary_sha256", "tracked_patch_sha256"):
            evidence[key] = record.get(key)
        evidence["protocol"] = _protocol(record_path.parent, record, images)
    if not report:
        if not images:
            raise ValueError("Expected report.json or PNG captures")
        return {}, images
    data = _read(report)
    _report(data, evidence)
    if "protocol" in evidence and _count(evidence["protocol"]["command"], "--frames") != data["frames"]:
        raise ValueError("Measured frames differ from --frames")
    return data, images


def _fields(before, after, options, result):
    for option in options:
        field, sep, text = option.partition("=")
        if field in result:
            raise ValueError(f"Duplicate field {field}")
        a, b = _value(before, field), _value(after, field)
        tolerance = _number(text) if sep else 0
        if tolerance < 0 or (sep and (type(a) not in (int, float) or type(b) not in (int, float))):
            raise ValueError(f"Invalid absolute tolerance for {field}")
        result[field] = dict(before=a, after=b, tolerance=tolerance)
        # Compare on the reported decimal scale at the inclusive tolerance boundary.
        same = type(a) is type(b) and a == b
        if sep:
            same = abs(Decimal(str(a)) - Decimal(str(b))) <= Decimal(str(tolerance))
        if not same:
            raise Failure(f"{field} changed from {a!r} to {b!r} (tolerance {tolerance})")


def _image(path, evidence):
    from PIL import Image

    try:
        with path.open("rb") as stream:
            # Pillow silently truncates 16-bit RGB to 8 bits on load.
            if stream.read(25)[24:] != b"\x08":
                raise ValueError(f"Expected an 8-bit PNG in {path}")
            with Image.open(stream, formats=["PNG"]) as image:
                if image.n_frames != 1 or image.mode not in ("RGB", "RGBA"):
                    raise ValueError(f"Expected a single RGB or RGBA frame in {path}")
                context = evidence.get("context")
                args = evidence.get("protocol", {}).get("command", [])
                if context and not _count(args, "--resize-every"):
                    if image.size != (context["width"], context["height"]):
                        raise ValueError(f"Capture dimensions differ from report.json for {path}")
                image.verify()
        image = Image.open(path, formats=["PNG"])
        image.load()
        return image
    except (Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError(f"Invalid PNG in {path}: {error}") from error


def _pixels(path, other, tolerance, result):
    from PIL import ImageChops

    with _image(path, result["before"]) as a, _image(other, result["after"]) as b:
        if a.size != b.size or a.mode != b.mode:
            raise ValueError(f"Incompatible PNGs: {a.size} {a.mode} vs {b.size} {b.mode}")
        channels = ImageChops.difference(a, b).split()
        peak = channels[0]
        for channel in channels[1:]:
            peak = ImageChops.lighter(peak, channel)
        return a.width * a.height, peak.getextrema()[1], sum(peak.histogram()[tolerance + 1:])


def _validate_schedule(data, args, sidecar):
    if data["reference_samples"] != _count(args, "--settled-reference", 1):
        raise ValueError(f"Recorded reference_samples differ in {sidecar}")
    views = _count(args, "--temporal-views", 1)
    if not views or data["view"] != data["submitted_frame"] % views:
        raise ValueError(f"Unexpected temporal view in {sidecar}")


def _sidecar(path, evidence):
    sidecar = path.with_suffix(".json")
    if not path.name.startswith("frame-") or not sidecar.exists():
        return None
    data = _read(sidecar)
    if type(data.get("frame")) is not int or data["frame"] < 0 or path.name != f'frame-{data["frame"]:06d}.png':
        raise ValueError(f"Invalid frame number in {sidecar}")
    for key in ("camera_cut", "history_reset"):
        if type(data.get(key)) is not bool:
            raise ValueError(f"Expected boolean {key} in {sidecar}")
    for key in ("submitted_frame", "reference_samples", "view", "input_width", "input_height"):
        minimum = 0 if key in ("submitted_frame", "view") else 1
        if type(data.get(key)) is not int or data[key] < minimum:
            raise ValueError(f"Invalid {key} in {sidecar}")
    if data["submitted_frame"] != (data["frame"] + 1) * data["reference_samples"] - 1:
        raise ValueError(f"Inconsistent submitted_frame in {sidecar}")
    if "protocol" in evidence:
        _validate_schedule(data, evidence["protocol"]["command"], sidecar)
    jitter = data.get("jitter")
    if not isinstance(jitter, list) or len(jitter) != 2 or any(type(n) not in (int, float) for n in jitter):
        raise ValueError(f"Invalid jitter in {sidecar}")
    return data


def validate_run(path, require_images=False):
    """Validate a single run_checked directory for the validation, timing or capture runner."""
    files = _files(Path(path))
    if "record.json" not in files:
        raise ValueError("Missing record.json")
    evidence = {}
    report, images = _inputs(files, evidence)
    if not report:
        raise ValueError("Missing report.json")
    if require_images and not images:
        raise ValueError("Missing recorded sequence")
    for frame in images.values():
        if _sidecar(frame, evidence) is None and require_images:
            raise ValueError(f"Missing frame metadata for {frame}")
        _image(frame, evidence).close()
    del evidence["protocol"]
    return dict(evidence, images=len(images))


def _compare(args, result):
    before, after = result["before"], result["after"]
    result["source"] = str(args.before)
    left = _files(args.before)
    identities = _identities(left)
    result["source"] = str(args.after)
    right = _files(args.after)
    if identities & _identities(right):
        raise ValueError("Two distinct sets of input files are required")
    result["source"] = str(args.before)
    a, left = _inputs(left, before)
    result["source"] = str(args.after)
    b, right = _inputs(right, after)
    for section in ("protocol", "context", "checks"):
        old, new = before.get(section, {}), after.get(section, {})
        for key in sorted(old.keys() | new.keys()):
            if type(old.get(key)) is not type(new.get(key)) or old.get(key) != new.get(key):
                raise ValueError(f"Incompatible {section}: {key} differs")
    if left.keys() != right.keys():
        raise ValueError(f"Unmatched capture: {min(left.keys() ^ right.keys())}")
    if not left and args.pixel_tolerance is not None:
        raise ValueError("Pixel tolerance requires PNGs")
    tolerance = args.pixel_tolerance or 0
    if not 0 <= tolerance < 255:
        raise ValueError("Pixel tolerance must be in 0..254")
    _fields(a, b, args.field, result["fields"])
    metrics = result["metrics"]
    metrics["report_checks"] = len(before.get("checks", {})) + len(result["fields"])
    _images(left, right, tolerance, result)


def _images(left, right, tolerance, result):
    metrics = result["metrics"]
    for name in sorted(left):
        p, q = left[name], right[name]
        result["_pair"] = {"reference": str(p), "candidate": str(q)}
        result["source"] = str(q)
        old, new = _sidecar(p, result["before"]), _sidecar(q, result["after"])
        if old != new:
            if old is None or new is None:
                raise ValueError(f"Unmatched frame metadata for {name}")
            changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            raise Failure(f"Frame metadata changed for {name}: {', '.join(changed)}")
        count, delta, different = _pixels(p, q, tolerance, result)
        metrics["images"] += 1
        metrics["pixels"] += count
        metrics["max_delta"] = max(metrics["max_delta"], delta)
        metrics["different_pixels"] += different
        if different:
            raise Failure(f"{q.name}: {different} of {count} pixels outside tolerance {tolerance}, max delta {delta}")


def run(args):
    ticket = getattr(args, "ticket", None)
    if bool(ticket) != bool(getattr(args, "head", None)):
        raise ValueError("Use --ticket and --head together")
    result = dict(status="pass", scope="recorded checks and pixels only, performance not assessed",
                  performance="not_assessed", findings=[], fields={},
                  before={"path": str(args.before)}, after={"path": str(args.after)},
                  metrics=dict(images=0, pixels=0, different_pixels=0, max_delta=0,
                               pixel_tolerance=args.pixel_tolerance or 0))
    try:
        _compare(args, result)
    except (Failure, OSError, ValueError, ImportError, OverflowError, RecursionError, SyntaxError) as error:
        result["status"] = "fail" if isinstance(error, Failure) else "incomplete"
        result["findings"].append(dict(rule="equivalence." + result["status"], path=result["source"],
                                       line=getattr(error, "lineno", 1) or 1, severity="error", message=str(error)))
    for side in ("before", "after"):
        result[side].pop("protocol", None)  # Keep raw command lines and environment variables private.
    pair = result.pop("_pair", {})
    if ticket and result["status"] != "pass":
        import tickets
        files = {k: Path(p) for k, p in pair.items()}
        for side in ("before", "after"):
            path = getattr(args, side)
            if path.is_file():
                files[side] = path
            if not path.is_dir() and path.name not in ("report.json", "record.json"):
                continue
            for name in ("record.json", "report.json", "log.txt"):
                item = path / name if path.is_dir() else path.parent / name
                if item.is_file() and not item.is_symlink():
                    files[side + "-" + name] = item
        with tickets.locked(ticket) as row:
            tickets.incident(row, args.head, result["findings"][0]["message"], files)
            result["incident"] = row["incidents"][-1]
    del result["source"]
    return result
