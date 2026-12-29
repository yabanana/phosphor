"""Exact observable equivalence of small, total, deterministic Mealy machines."""

from collections import defaultdict, deque
from itertools import combinations


def _label(value):
    return isinstance(value, str) and 1 <= len(value) <= 128 and not value.isspace()


def _validate(machine):
    fields = {"initial", "inputs", "states", "forbidden", "require_minimal"}
    if not isinstance(machine, dict) or not machine.keys() <= fields:
        raise ValueError(f"Expected an object with fields from {sorted(fields)}")
    states = machine.get("states")
    if not isinstance(states, dict) or not 1 <= len(states) <= 64 or not all(map(_label, states)):
        raise ValueError("Expected 1..64 states with nonblank names of at most 128 characters")
    initial = machine.get("initial")
    if not _label(initial) or initial not in states:
        raise ValueError("initial must name a declared state")
    inputs = machine.get("inputs")
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 32 or not all(map(_label, inputs)):
        raise ValueError("Expected 1..32 nonblank inputs of at most 128 characters")
    domain = set(inputs)
    if len(domain) != len(inputs):
        raise ValueError("Duplicate input")
    forbidden = machine.get("forbidden", [])
    if (not isinstance(forbidden, list) or len(forbidden) > len(states) or not all(map(_label, forbidden))
            or len(set(forbidden)) != len(forbidden) or not set(forbidden) <= states.keys()):
        raise ValueError("forbidden must list distinct declared states")
    if not isinstance(machine.get("require_minimal", False), bool):
        raise ValueError("require_minimal must be a boolean")
    _validate_edges(states, domain)


def _validate_edges(states, domain):
    for state, row in states.items():
        if not isinstance(row, dict) or row.keys() != domain:
            raise ValueError(f"State {state!r} must define exactly the declared inputs")
        for symbol, edge in row.items():
            if not isinstance(edge, list) or len(edge) != 2 or not all(map(_label, edge)):
                raise ValueError(f"Expected [next, output] with nonblank labels of at most 128 characters "
                                 f"at {state!r}, {symbol!r}")
            if edge[0] not in states:
                raise ValueError(f"Unknown target {edge[0]!r} at {state!r}, {symbol!r}")


def _prefixes(machine):
    initial = machine["initial"]
    paths = {initial: []}
    queue = deque([initial])
    while queue:
        state = queue.popleft()
        for symbol in machine["inputs"]:
            target, _ = machine["states"][state][symbol]
            if target not in paths:
                paths[target] = paths[state] + [symbol]
                queue.append(target)
    return paths


def _distinguishing_traces(machine, reachable):
    """Propagate shortest distinguishing words backwards through unordered pairs."""
    suffixes = {}
    predecessors = defaultdict(list)
    for left, right in combinations(sorted(reachable), 2):
        for symbol in machine["inputs"]:
            a, x = machine["states"][left][symbol]
            b, y = machine["states"][right][symbol]
            if x != y:
                suffixes[left, right] = [symbol]
                break
            if a != b:
                predecessors[tuple(sorted((a, b)))].append(((left, right), symbol))

    queue = deque(suffixes)
    while queue:
        pair = queue.popleft()
        for parent, symbol in predecessors[pair]:
            if parent not in suffixes:
                suffixes[parent] = [symbol] + suffixes[pair]
                queue.append(parent)

    return suffixes


def _minimize(machine, reachable):
    # Every unmarked pair has equal outputs and equal or unmarked successors on every input.
    suffixes = _distinguishing_traces(machine, reachable)
    classes = []
    for state in sorted(reachable):
        for group in classes:
            if (group[0], state) not in suffixes:
                group.append(state)
                break
        else:
            classes.append([state])
    witnesses = [dict(left=a, right=b, suffix=suffixes[a, b])
                 for a, b in combinations((group[0] for group in classes), 2)]
    return classes, witnesses


def _counterexample(model, candidate):
    """Visit each reachable pair once, in order of increasing trace length."""
    start = model["initial"], candidate["initial"]
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        (left, right), prefix = queue.popleft()
        for symbol in model["inputs"]:
            a, x = model["states"][left][symbol]
            b, y = candidate["states"][right][symbol]
            if x != y:
                return dict(inputs=prefix + [symbol], model_output=x, candidate_output=y)
            if (a, b) not in seen:
                seen.add((a, b))
                queue.append(((a, b), prefix + [symbol]))
    return None


def _finding(path, rule, message, severity="error"):
    return dict(rule=rule, path=path, line=1, severity=severity, message=message)


def _inspect(machine, path, result):
    states = machine["states"]
    prefixes = _prefixes(machine)
    classes, witnesses = _minimize(machine, prefixes)
    unreachable = sorted(states.keys() - prefixes.keys())
    forbidden = {s: prefixes[s] for s in machine.get("forbidden", []) if s in prefixes}
    result[path] = dict(classes=classes, prefixes=prefixes, witnesses=witnesses,
                        unreachable=unreachable, forbidden_traces=forbidden)
    counts = dict(declared_states=len(states), reachable_states=len(prefixes), minimum_bits=(len(classes) - 1).bit_length(),
                  minimal_states=len(classes), transitions=len(states) * len(machine["inputs"]))
    prefix = "" if path == "model" else "candidate_"
    result["metrics"].update({prefix + key: value for key, value in counts.items()})

    findings = result["findings"]
    severity = "error" if machine.get("require_minimal") else "warning"
    if unreachable:
        findings.append(_finding(path, "unreachable", f"Unreachable states {unreachable}", severity))
    for group in classes:
        if len(group) > 1:
            findings.append(_finding(path, "redundant", f"Equivalent states {group}", severity))
    for state, trace in forbidden.items():
        findings.append(_finding(path, "forbidden", f"Reached forbidden state {state!r} via {trace}"))


def analyze(model: dict, candidate: dict | None = None) -> dict:
    """Check each machine independently, then compare outputs on all common input histories."""
    result = dict(metrics={}, findings=[], status="incomplete")
    path = "model"
    try:
        _validate(model)
        if candidate is not None:
            path = "candidate"
            _validate(candidate)
            if set(model["inputs"]) != set(candidate["inputs"]):
                raise ValueError("Input domains differ")
    except ValueError as error:
        result["findings"].append(_finding(path, "invalid-machine", str(error)))
        return result

    _inspect(model, "model", result)
    if candidate is not None:
        _inspect(candidate, "candidate", result)
        trace = _counterexample(model, candidate)
        result["comparison"] = dict(equivalent=trace is None, counterexample=trace)
        if trace is not None:
            message = f"On {trace['inputs']} expected {trace['model_output']!r}, got {trace['candidate_output']!r}"
            result["findings"].append(_finding("candidate", "divergence", message))
    result["status"] = "fail" if any(f["severity"] == "error" for f in result["findings"]) else "pass"
    return result
