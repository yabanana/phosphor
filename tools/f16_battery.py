#!/usr/bin/env python3
"""F16 ticket 46 (brief 46a): the final battery driver -- RED STUB (inert: every function returns None, [], {} or 0).

  python3 -I tools/f16_battery.py plan OUT [--repo DIR] [--manifest DIR] [--from N] [--row N ...] [--markers required|all] [--allow-open-prep]
  python3 -I tools/f16_battery.py run OUT [the same options]
  python3 -I tools/f16_battery.py self-test --out DIR --inputs BUILD_DIR --image-diff PATH [--repo DIR]
"""
import argparse
import dataclasses
import pathlib
import sys
from dataclasses import dataclass, field

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RAW_FLOCK_TOOLS = ()  # F16 ticket 46a (red stub)
BUSY_RULES = {}  # F16 ticket 46a (red stub)
DEFAULT_DERIVED_RIG_KEYS = ()  # F16 ticket 46a (red stub)
DEFAULT_TIMEOUT = 0  # F16 ticket 46a (red stub)
POPEN = None  # F16 ticket 46a (red stub)
KILLPG = None  # F16 ticket 46a (red stub)
SIGNAL = None  # F16 ticket 46a (red stub)


class UsageError(RuntimeError):
    pass


class PlanError(UsageError):
    pass


@dataclass(frozen=True)
class Manifest:
    steps: dict = field(default_factory=dict)
    markers: tuple = ()
    partition: dict = field(default_factory=dict)
    exclusions: dict = field(default_factory=dict)
    owner_answers: dict = field(default_factory=dict)
    accepted_changes: dict = field(default_factory=dict)


EMPTY_MANIFEST = Manifest()


def load_manifest(path):
    return None  # F16 ticket 46a (red stub)


@dataclass
class Step:
    id: str = ""
    row: int = 0
    name: str = ""
    kind: str = "command"
    argv: list = field(default_factory=list)
    lock: str = "none"
    env: dict = field(default_factory=dict)
    cwd: str = "{ROOT}"
    expect_exit: tuple = (0,)
    expect_regex: str = None
    reject_regex: str = None
    fatal: bool = False
    timeout: int = 0
    disk_gib: float = None
    owner: str = None
    marker: str = None
    source: str = "ticket"
    builtin: str = None
    args: dict = field(default_factory=dict)
    pre: list = field(default_factory=list)
    post: list = field(default_factory=list)
    plan_text: str = None
    declared_lock: str = None
    min_free_gib: float = None


@dataclass
class Findings:
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def names(self):
        return []  # F16 ticket 46a (red stub)


@dataclass
class Options:
    from_row: int = None
    rows: tuple = ()
    markers: str = "required"
    allow_open_prep: bool = False


@dataclass
class Invocation:
    step_id: str = ""
    only: list = field(default_factory=list)
    variant: str = None
    family: str = None
    validate: bool = False
    api_only: bool = False
    signal: str = None
    timeout: int = None
    extras: list = field(default_factory=list)


class Context:
    def __init__(self, out, phase, manifest_dir=None):
        self.out = None  # F16 ticket 46a (red stub)


class Battery:
    def __init__(self, ctx, runner=None, query=None, read_brief=None, clock=None, registry=None, manifest=EMPTY_MANIFEST, options=None):
        self.ctx = ctx

    def build_plan(self):
        return []  # F16 ticket 46a (red stub)

    def execute(self, plan, resume_from=None):
        return 0  # F16 ticket 46a (red stub)


def default_runner(argv, env, cwd, log_path, timeout):
    return 0  # F16 ticket 46a (red stub)


def default_query(argv, cwd, timeout):
    return (0, "")  # F16 ticket 46a (red stub)


def step_folder(out, step_id, k=None):
    return None  # F16 ticket 46a (red stub)


def step_log(out, step_id, k=None, suffix=""):
    return None  # F16 ticket 46a (red stub)


def next_run(out, step_id):
    return 0  # F16 ticket 46a (red stub)


def newest_pass_run(out, step_id):
    return None  # F16 ticket 46a (red stub)


def next_attempt(out):
    return 0  # F16 ticket 46a (red stub)


def attempt_folder(out, n):
    return None  # F16 ticket 46a (red stub)


def choose_attempt(out):
    return None  # F16 ticket 46a (red stub)


def expand_argv(template, ctx, step_id=None, k=None, strict=False, check=None):
    return []  # F16 ticket 46a (red stub)


def lock_class(argv, declared=None):
    return None  # F16 ticket 46a (red stub)


def validate_step(step, read_brief=None):
    return None  # F16 ticket 46a (red stub)


def is_busy(argv, code, log_text):
    return False  # F16 ticket 46a (red stub)


def write_binary_sha256(out, paths):
    return None  # F16 ticket 46a (red stub)


def check_resume(out):
    return None  # F16 ticket 46a (red stub)


def variant_only(spec, name):
    return None  # F16 ticket 46a (red stub)


def rigless_script(spec, name):
    return None  # F16 ticket 46a (red stub)


def rest(registry):
    return []  # F16 ticket 46a (red stub)


def capture_rest(registry):
    return []  # F16 ticket 46a (red stub)


def rt_capture(spec):
    return None  # F16 ticket 46a (red stub)


def default_partition(registry, derived=DEFAULT_DERIVED_RIG_KEYS):
    return {}  # F16 ticket 46a (red stub)


def check_partition(registry, invocations):
    return None  # F16 ticket 46a (red stub)


def files_identical(a, b):
    return None  # F16 ticket 46a (red stub)


def compare_files(pairs):
    return Findings()  # F16 ticket 46a (red stub)


def compare_tree(left, right, pattern):
    return Findings()  # F16 ticket 46a (red stub)


def registration(ctest_json, compile_commands, repo):
    return Findings()  # F16 ticket 46a (red stub)


def f15_states(baseline, candidate, baseline_dir=None, candidate_dir=None, accepted=None, expected_red=None):
    return Findings()  # F16 ticket 46a (red stub)


def f13_states(baseline, candidate):
    return Findings()  # F16 ticket 46a (red stub)


def apple9_f15(out, baseline):
    return Findings()  # F16 ticket 46a (red stub)


def completeness(registry, documents, exclusions=None, required_controls=None, gate_ids=None, derived=DEFAULT_DERIVED_RIG_KEYS):
    return Findings()  # F16 ticket 46a (red stub)


def allocations(reports, base, o7):
    return Findings()  # F16 ticket 46a (red stub)


def o7_commands(registry, check, binary, step_dir):
    return []  # F16 ticket 46a (red stub)


def battery_self_test(out, inputs, image_diff, repo=None, query=None):
    return ([], False)  # F16 ticket 46a (red stub)


def main(argv=None, runner=None, query=None, read_brief=None, clock=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--repo")
        p.add_argument("--manifest")
        p.add_argument("--from", dest="from_row", type=int)
        p.add_argument("--row", dest="rows", type=int, action="append", default=[])
        p.add_argument("--markers", choices=["required", "all"], default="required")
        p.add_argument("--allow-open-prep", action="store_true")
    p = sub.add_parser("self-test")
    p.add_argument("--out", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--image-diff", required=True)
    p.add_argument("--repo")
    parser.parse_args(argv)
    return 0  # F16 ticket 46a (red stub)


if __name__ == "__main__":
    raise SystemExit(main())
