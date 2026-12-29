"""Phosphor quality CLI. The snapshot commands never execute source from a revision."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import architecture
import compare
import duplicates
import formal
import snapshot
import tickets

STATIC = {
    "inspect": "profile this checkout or a commit, including architecture and MSL",
    "hotspots": "rank functions by a single metric",
    "architecture": "inspect include dependencies, class coupling and call structure",
    "duplication": "find repeated token windows including renamed identifiers",
    "dead-code": "flag possible unused state, indirection and repeated work",
    "shaders": "audit C++/MSL layout, bindings, includes, variants and histories",
    "diff": "compare the working tree or a commit with the specified base",
    "review": "report newly introduced diagnostics and affected paths",
}
STATUS = {"pass": 0, "planned": 0, "fail": 1, "incomplete": 2}


def positive(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    main = argparse.ArgumentParser(prog="./phosphor quality", description=__doc__, allow_abbrev=False)
    main.add_argument("--at", type=Path, help="apply this CLI to another worktree of the same Git repository")
    commands = main.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        child = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        child.add_argument("--json", action="store_true", help="full structured report on stdout")
        child.add_argument("--output", type=Path, help="also save JSON to a new file")
        child.add_argument("--limit", type=positive, default=10, help="maximum examples in text output")
        return child

    for name, description in STATIC.items():
        sub = command(name, description)
        sub.add_argument("--head", default="WORKTREE", help="Git ref or WORKTREE (default)")
        if name in ("diff", "review"):
            sub.add_argument("--base", default="HEAD", help="Git ref (default HEAD)")
        if name == "review":
            tickets.add_arguments(command, sub)
            sub.add_argument("--formal", action="store_true", help="also require the built-in Z3 obligations on the candidate")
        if name in ("inspect", "duplication", "review", "diff"):
            sub.add_argument("--min-tokens", type=positive, default=100)
        if name in ("hotspots", "inspect"):
            sub.add_argument("--sort", choices=compare.FIELDS, default="cognitive")
    import integrations
    import equivalence
    import mutation
    import identity
    import writer_guard
    import advisor
    advisor.add_arguments(command("consult", "plan or request a bounded read-only Codex consultation"))
    advisor.add_arguments(command("worker", "assign an open CPU ticket to a Sol xhigh writer"))
    identity.add_arguments(command("identity", "audit a refactor manifest and archived captures offline"))
    writer_guard.add_arguments(command("writer", "plan a guarded writer build or inspect its cache and link graph"))
    command("doctor", "check tool discovery and available project drivers")
    formal.add_arguments(command("prove", "refute source-linked and model contracts with Z3"),
                         command("states", "minimize or compare finite deterministic state machines"), positive)
    runner = command("run", "plan a native check, or run it with --execute")
    integrations.add_arguments(runner)
    equivalence.add_arguments(command("equivalence", "compare recorded reports, images or sequences offline"))
    mutant = command("mutation", "try one isolated, deterministic CPU mutation")
    mutation.add_arguments(mutant)
    for sub in (runner, mutant):
        sub.add_argument("--ticket", help="attach actual evidence to the exact ticket commit")
    return main


def analyze(files, args):
    import metal
    mode = args.command
    full = mode in ("inspect", "review", "diff")
    sections = []
    code = snapshot.sources(files)
    if full or mode in ("architecture", "hotspots", "dead-code"):
        import structure
        sections.append(structure.analyze(files))
    if full or mode == "architecture":
        sections.append(architecture.analyze(files))
    if full or mode == "dead-code":
        sections.append(architecture.review_signals(files))
    if full or mode == "duplication":
        sections.append(duplicates.analyze(files, args.min_tokens))
    if full or mode == "shaders":
        sections.append(metal.analyze(files))
    result = {"metrics": {}, "findings": []}
    for section in sections:
        result["metrics"].update(section.pop("metrics"))
        result["findings"].extend(section.pop("findings"))
        result.update(section)
    if full:
        result["metrics"]["source_files"] = len(code)
        result["metrics"]["physical_lines"] = sum(len(text.splitlines()) for text in code.values())
    if mode == "shaders" and not any(p.endswith(".metal") for p in code):
        raise ValueError("No MSL translation units in snapshot")
    return result


def scan(args):
    files, revision = snapshot.read(args.head)
    result = analyze(files, args)
    if args.command in ("diff", "review"):
        base, previous = snapshot.read(args.base)
        original = result if files == base else analyze(base, args)
        result = compare.compare(original, result, base, files)
        result["base"] = previous
    if hasattr(args, "sort"):
        result["functions"].sort(key=lambda row: -row[args.sort])
    result["head"] = revision
    result["scope"] = "static"
    result["findings"].sort(key=lambda f: (f["severity"] != "error", f["rule"], f["path"], f["line"]))
    result["status"] = "fail" if any(f["severity"] == "error" for f in result["findings"]) else "pass"
    if "changes" in result:
        coverage = result["coverage"]
        lost = set(coverage["after"]["parse_errors"]) - set(coverage["before"]["parse_errors"])
        if lost:
            result["parser_regressions"] = sorted(lost)
            if result["status"] == "pass":
                result["status"] = "incomplete"
                result["reason"] = f"New parser recovery in {len(lost)} files: " + ", ".join(sorted(lost)[:args.limit])
    if args.command == "review":
        compare.review(result)
        import policy
        result["protected_changes"] = policy.protection([p for group in result["changes"].values() for p in group])
        if "tools/quality/formal.py" in result["protected_changes"]:
            previous_cases, current_cases = policy.cases(base), policy.cases(files)
            result["proof_cases"] = dict(added=sorted(current_cases - previous_cases),
                                         removed=sorted(previous_cases - current_cases))
        formal.attach_review(result, files, args.formal)
    return result


def dispatch(args):
    import advisor
    import identity
    import writer_guard
    import equivalence
    if args.command in tickets.COMMANDS or args.command == "review" and args.ticket:
        return tickets.run(args, scan)
    if args.command == "review" and any((args.reviewer, args.axis, args.verdict, args.note)):
        raise ValueError("A review verdict needs --ticket")
    if args.command in STATIC:
        return scan(args)
    handlers = {"consult": advisor.run, "worker": advisor.run, "identity": identity.run, "writer": writer_guard.run,
                "prove": formal.prove, "states": formal.states, "equivalence": equivalence.run}
    if args.command in handlers:
        return handlers[args.command](args)
    if args.command == "mutation":
        import mutation
        return tickets.execute(args, mutation.run)
    import integrations
    return integrations.doctor() if args.command == "doctor" else tickets.execute(args, integrations.run)


def show_peaks(report):
    if "touched_peaks" not in report:
        print("  Touched C++ file peaks not recorded")
        return
    for side, peaks in report["touched_peaks"].items():
        if not peaks:
            print(f"  Touched C++ files ({side}) no measured definitions")
        for metric, row in peaks.items():
            print(f"  Touched C++ files ({side}) {metric} peak {row[metric]} "
                  f"{row['path']}:{row['line']} {row['signature']}" + (" (partial)" if row["partial"] else ""))


def show_diff(result, limit):
    if "proof_cases" in result:
        print("Declared proof case changes:", result["proof_cases"])
    if result.get("protected_changes"):
        print("Review changed guarantees and replacement evidence:", ", ".join(result["protected_changes"]))
    print("Files:", ", ".join(f"{len(v)} {k}" for k, v in result["changes"].items()))
    print("Baseline diagnostics:", result["baseline_findings"], "resolved:", len(result["resolved"]))
    print(f"Paired and unique decisions: +{result['added_decisions']} / -{result['removed_decisions']}")
    show_peaks(result)
    if result.get("suggested_checks"):
        print("Suggested checks (not executed):", ", ".join(result["suggested_checks"]))
    for key, delta in result["metrics"].items():
        if delta:
            print(f"  {key}: {result['before_metrics'].get(key,0)} -> {result['after_metrics'].get(key,0)} ({delta:+})")
    for change in result["functions"][:limit]:
        print(change["path"], change["line"], change["signature"], change["change"],
              {k: v for k, v in change.get("delta", {}).items() if v})
    if result["impacted"]:
        print("Direct dependents:", ", ".join(result["impacted"][:limit]))


def show_structure(result, limit):
    coverage = result.get("coverage", {})
    coverage = coverage.get("after", coverage)
    if "parser_files" in coverage:
        print("C++ estimates. Files with parser recovery:", len(coverage["parse_errors"]),
              "skipped definitions:", len(coverage["skipped_definitions"]))
    if result["command"] in ("inspect", "hotspots"):
        print("  CC   Cog  Nest  Out  Function")
        for row in result.get("functions", [])[:limit]:
            print(f"{row['cyclomatic']:4} {row['cognitive']:5} {row['nesting']:5} {row['fan_out']:4}",
                  f"{row['path']}:{row['line']}", row["name"], "(partial)" if row["partial"] else "")
    if result["command"] == "architecture":
        for row in sorted(result["includes"], key=lambda n: -n["fan_in"])[:limit]:
            print(f"  {row['path']} included by {row['fan_in']} files, includes {row['fan_out']}")
        for row in sorted(result["classes"], key=lambda c: -c["coupling"])[:limit]:
            print(f"  {row['name']} coupling {row['coupling']}, shared field pairs "
                  f"{row['shared_field_pairs']}/{row['method_pairs']}")


def show_findings(findings, limit):
    print("Diagnostics:", len(findings), dict(Counter(f["rule"] for f in findings)))
    # Sample across kinds before repeating a frequent finding.
    seen, examples, more = set(), [], []
    for item in findings:
        (more if item["rule"] in seen else examples).append(item)
        seen.add(item["rule"])
    for f in (examples + more)[:limit]:
        print(f"  {f['path']}:{f['line']} {f['severity']} {f['rule']} {f['message']}")


def show_measurements(result, limit):
    if "ticket" in result:
        print("Base:", result["base"], "candidate:", result.get("candidate", {}).get("commit", "pending"))
        for key, value in result["metrics"].items():
            print(f"  {key}: {value}")
        if result["command"] in ("checkpoint", "ready", "audit"):
            for key, phase in (("candidate", "ready"), ("first", "checkpoint")):
                if key in result:
                    print(f"  Recorded {phase} {result[key]['commit']}")
                    show_peaks(result[key].get("report", {}))
                    break
        return
    for side in ("base", "head"):
        if side in result:
            rev = result[side]
            print(side, rev["ref"], rev["commit"][:12], "snapshot", rev["source_sha256"][:12])
    if "changes" in result:
        show_diff(result, limit)
    else:
        for name, value in result.get("metrics", {}).items():
            print(f"  {name}: {value}")
    show_structure(result, limit)


def display(result, limit):
    print(f"{result['command']}  {result['status'].upper()}  {result.get('scope', '')}")
    if result.get("summary") and result["command"] == "audit":
        print("Tickets:", ", ".join(f"{key}={value}" for key, value in result["summary"].items()))
    if "reason" in result:
        print(result["reason"])
        if "metrics" not in result:
            return
    show_measurements(result, limit)
    formal.display(result)
    for name, path in result.get("tools", {}).items():
        print(f"  {name}: {path or 'unavailable'}")
    for step in result.get("steps", []):
        print(f"  {step['command']} [{step.get('exit', 'planned')}]")
        if step.get("log"):
            print(step["log"][-2500:])
    if "findings" in result:
        show_findings(result["findings"], limit)
    if result.get("artifacts"):
        print("Artifacts:", result["artifacts"])
    if result.get("advice"):
        print(result["advice"])
    if result.get("report"):
        print(result["report"])
    if result.get("scope") == "static":
        print("Static checks only. Warnings require review. No CPU, image or device acceptance.")


def select_worktree(args):
    if not args.at:
        return
    if args.command in ("consult", "worker") or tickets.is_writer():
        raise ValueError("Use the configured launcher without --at for delegation or writer sessions")
    root = args.at.resolve(strict=True)
    trees = snapshot.git("worktree", "list", "--porcelain", "-z").split(b"\0")
    if not args.at.is_absolute() or b"worktree " + os.fsencode(root) not in trees:
        raise ValueError("Use the absolute root of a registered worktree from this repository")
    common = tickets.directory()
    os.chdir(root)
    if common != tickets.directory():
        raise ValueError("Worktree repository changed")


def main():
    try:
        args = parser().parse_args()
    except ModuleNotFoundError as e:
        print(f"{e}. Install tools/quality/requirements.txt or use uv.", file=sys.stderr)
        return 2
    try:
        select_worktree(args)
        if args.output and (args.output.exists() or args.output.is_symlink()):
            raise ValueError(f"Output already exists: {args.output}")
        result = dispatch(args)
        result.update(schema=1, command=args.command)
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload + "\n")
    except (OSError, ValueError, ImportError, RecursionError) as error:
        result = dict(schema=1, command=args.command, status="incomplete", reason=str(error))
        payload = json.dumps(result)
    if args.json:
        print(payload)
    else:
        display(result, args.limit)
    return STATUS[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
