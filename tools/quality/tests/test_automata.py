"""Replay the reported certificates against the original Mealy tables."""

from itertools import combinations
import json
from pathlib import Path
import unittest

from hypothesis import given, strategies as st

from automata import analyze


def chain(size):
    states = {}
    for i in range(size):
        target = min(i + 1, size - 1)
        states[str(i)] = {"step": [str(target), "done" if i == target else "wait"]}
    return dict(initial="0", inputs=["step"], states=states)


def replay(machine, inputs):
    state = machine["initial"]
    outputs = []
    for symbol in inputs:
        state, output = machine["states"][state][symbol]
        outputs.append(output)
    return state, outputs


class Automata(unittest.TestCase):
    @given(st.lists(st.sampled_from(["frame-A", "frame-B", "clear-A", "clear-B"]), max_size=100))
    def test_two_views_against_a_set_of_available_histories(self, events):
        source = Path(__file__).resolve().parents[1] / "models/history.json"
        machine = json.loads(source.read_text())
        available = set()
        expected = []
        for event in events:
            operation, view = event.split("-")
            if operation == "clear":
                available.discard(view)
                expected.append("ok")
            else:
                expected.append("reuse" if view in available else "reset")
                available.add(view)
        self.assertEqual(replay(machine, events)[1], expected)

    def test_replay_every_distinction_including_delayed_outputs(self):
        machine = chain(5)
        result = analyze(machine)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["metrics"], dict(declared_states=5, reachable_states=5,
                                                 minimal_states=5, minimum_bits=3, transitions=5))
        proof = json.loads(json.dumps(result))["model"]
        pairs = set(combinations(machine["states"], 2))
        for witness in proof["witnesses"]:
            a, b = witness["left"], witness["right"]
            pairs.remove((a, b))
            suffix = witness["suffix"]
            self.assertEqual(suffix, ["step"] * (5 - int(b)))
            outputs = []
            for state in (a, b):
                prefix = proof["prefixes"][state]
                self.assertEqual(replay(machine, prefix)[0], state)
                outputs.append(replay(machine, prefix + suffix)[1][len(prefix):])
            self.assertEqual(outputs[0][:-1], outputs[1][:-1])
            self.assertNotEqual(outputs[0][-1], outputs[1][-1])
        self.assertFalse(pairs)

    def test_equivalent_cycles_and_reversed_input_order(self):
        machine = dict(initial="a", inputs=["tick", "reset"], states={
            "a": {"tick": ["b", "even"], "reset": ["a", "ok"]},
            "b": {"tick": ["c", "odd"], "reset": ["a", "ok"]},
            "c": {"tick": ["d", "even"], "reset": ["c", "ok"]},
            "d": {"tick": ["a", "odd"], "reset": ["c", "ok"]},
        })
        reduced = dict(initial="x", inputs=["reset", "tick"], states={
            "x": {"tick": ["y", "even"], "reset": ["x", "ok"]},
            "y": {"tick": ["x", "odd"], "reset": ["x", "ok"]},
        })
        result = analyze(machine, reduced)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["model"]["classes"], [["a", "c"], ["b", "d"]])
        self.assertEqual(result["comparison"], dict(equivalent=True, counterexample=None))
        self.assertEqual([f["severity"] for f in result["findings"]], ["warning", "warning"])
        machine["require_minimal"] = True
        self.assertEqual(analyze(reduced, machine)["status"], "fail")

    def test_unreachable_behavior_is_excluded_but_still_validated(self):
        machine = chain(1)
        machine["states"]["hidden"] = {"step": ["hidden", "different"]}
        machine["forbidden"] = ["hidden"]
        result = analyze(machine, chain(1))
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["model"]["classes"], [["0"]])
        self.assertEqual(result["model"]["unreachable"], ["hidden"])
        self.assertEqual(result["findings"][0]["rule"], "unreachable")
        machine["require_minimal"] = True
        self.assertEqual(analyze(machine)["status"], "fail")
        machine["states"]["hidden"] = {}
        self.assertEqual(analyze(machine)["status"], "incomplete")

    def test_equivalence_does_not_hide_safety_failures(self):
        machine = chain(3)
        machine["forbidden"] = ["0", "2"]
        result = analyze(chain(3), machine)
        self.assertTrue(result["comparison"]["equivalent"])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["candidate"]["forbidden_traces"], {"0": [], "2": ["step", "step"]})
        self.assertEqual([f["path"] for f in result["findings"]], ["candidate", "candidate"])

    def test_shortest_product_counterexample_revisits_the_same_model_state(self):
        model = chain(1)
        candidate = chain(6)
        for machine in (model, candidate):
            machine["inputs"].append("jump")
            for row in machine["states"].values():
                row["step"][1] = "done"
                row["jump"] = ["0", "done"]
        candidate["states"]["0"]["jump"][0] = "4"
        candidate["states"]["5"]["step"][1] = "broken"
        result = analyze(model, candidate)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["comparison"], dict(equivalent=False, counterexample=dict(
            inputs=["jump", "step", "step"], model_output="done", candidate_output="broken")))

    def test_invalid_inputs_cannot_prove_equivalence(self):
        for invalid in ([], {}, dict(chain(1), typo=True), dict(chain(1), initial=[]),
                        dict(chain(1), initial="other"), dict(chain(1), inputs=[]),
                        dict(chain(1), inputs=["step", "step"]), dict(chain(1), inputs=[{}]),
                        dict(chain(1), states={"0": None}), dict(chain(1), require_minimal=1),
                        dict(chain(1), forbidden=["other"]), dict(chain(1), forbidden=[[]]),
                        dict(chain(1), inputs=[str(i) for i in range(33)]), chain(65)):
            with self.subTest(invalid=invalid):
                self.assertEqual(analyze(invalid)["status"], "incomplete")
        for edge in (None, {}, "00", ["0"], ["1", "ok"], ["0", False], ["0", " "],
                     ["0", "x" * 129], [[], "ok"], ["0", "ok", "extra"]):
            with self.subTest(edge=edge):
                machine = chain(1)
                machine["states"]["0"]["step"] = edge
                result = analyze(chain(1), machine)
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["findings"][0]["path"], "candidate")
        other = dict(initial="0", inputs=["wait"], states={"0": {"wait": ["0", "done"]}})
        self.assertEqual(analyze(chain(1), other)["status"], "incomplete")
