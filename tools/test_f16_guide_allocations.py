#!/usr/bin/env python3
"""F16 R7: tests of tools/f16_guide_allocations.py on synthetic logs (stdlib unittest, no GPU, no process)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_guide_allocations as tool  # noqa: E402

# The exact formats of src/platform/metal/gpu_memory.cpp (copied from a PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 run: categories hold spaces).
TRACE = "[INFO] [2026-12-06 19:41:52] /x/src/platform/metal/gpu_memory.cpp:170: GPU allocation {k}: Ray tracing '{label}' {b} bytes"
HEAP = "[INFO] [2026-12-06 19:41:52] /x/src/platform/metal/gpu_memory.cpp:98: GPU allocation {k}: placement heap {b} bytes"
LOAD = "\n".join(TRACE.format(k=k, label=f"Load {k}", b=1024) for k in range(1, 4))


def event(frame, first, last, cause="activation", measured=0, size=3 * 1048576):
    return f"LOBE-GUIDE-ALLOCATION frame {frame} | cause {cause} | allocations {first}-{last} | bytes {size} | measured {measured}"


def guide(k):
    return TRACE.format(k=k, label="Lobe guide", b=1048576)


class Judge(unittest.TestCase):
    def run_log(self, text, *flags):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "run.log"
            path.write_text(text, encoding="utf-8")
            return tool.main([str(path), *flags])

    def test_activation_in_the_warm_up_is_listed_and_met(self):
        text = "\n".join([LOAD, guide(4), guide(5), guide(6), event(80, 4, 6),
                          "TRANSPARENCY-ACTIVATION frame 80 | allocations 3 | measured 0"])
        events, traced, activations = tool.parse(text)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["cause"], "activation")
        self.assertEqual(len(activations), 1)
        lines, reasons = tool.judge(events, traced, activations, expect_activations=1)
        self.assertEqual(reasons, [])
        self.assertIn("  allocation 5: Ray tracing 'Lobe guide' 1048576 bytes", lines)
        self.assertEqual(self.run_log(text, "--expect-activations", "1"), 0)

    def test_measured_activation_fails_unless_allowed(self):
        text = "\n".join([LOAD, guide(4), event(200, 4, 4, measured=1, size=1048576)])
        self.assertEqual(self.run_log(text), 1)
        self.assertEqual(self.run_log(text, "--allow-measured"), 0)

    def test_untraced_or_unlabelled_allocation_fails(self):
        self.assertEqual(self.run_log("\n".join([LOAD, guide(4), event(80, 4, 5)])), 1)  # 5 is not traced
        unlabelled = TRACE.format(k=4, label="(no label)", b=16)
        self.assertEqual(self.run_log("\n".join([LOAD, unlabelled, event(80, 4, 4)])), 1)

    def test_expected_activation_count(self):
        text = "\n".join([LOAD, guide(4), event(80, 4, 4, cause="growth", size=1048576)])
        self.assertEqual(self.run_log(text, "--expect-activations", "0"), 0)
        self.assertEqual(self.run_log(text, "--expect-activations", "1"), 1)
        self.assertEqual(self.run_log(LOAD, "--expect-activations", "0"), 0)  # no event at all: nothing to list

    def test_placement_heap_backing_a_labelled_guide_is_listed(self):
        heap = lambda k: HEAP.format(k=k, b=134217728)
        text = "\n".join([LOAD, heap(4), guide(5), heap(6), guide(7), event(29, 4, 7, size=2 * 1048576)])
        events, traced, activations = tool.parse(text)
        self.assertEqual(traced[4], ("placement heap", None, 134217728))
        self.assertEqual(traced[5], ("Ray tracing", "Lobe guide", 1048576))
        lines, reasons = tool.judge(events, traced, activations, expect_activations=1)
        self.assertEqual(reasons, [])
        self.assertIn("  allocation 4: placement heap 134217728 bytes (backs allocation 5 'Lobe guide')", lines)
        self.assertEqual(self.run_log(text, "--expect-activations", "1"), 0)

    def test_placement_heap_without_a_labelled_resource_fails(self):
        heap = lambda k: HEAP.format(k=k, b=134217728)
        self.assertEqual(self.run_log("\n".join([LOAD, guide(4), heap(5), event(29, 4, 5)])), 1)  # heap at the end of the range
        unlabelled = TRACE.format(k=5, label="(no label)", b=16)
        self.assertEqual(self.run_log("\n".join([LOAD, heap(4), unlabelled, event(29, 4, 5)])), 1)

    def test_labels_with_an_apostrophe_parse(self):
        quoted = TRACE.format(k=6, label="Lobe guide's 'readback'", b=4096)
        events, traced, _ = tool.parse("\n".join([LOAD, guide(4), guide(5), quoted, event(29, 4, 6, size=2 * 1048576)]))
        self.assertEqual(traced[6], ("Ray tracing", "Lobe guide's 'readback'", 4096))
        lines, reasons = tool.judge(events, traced, [])
        self.assertEqual(reasons, [])
        self.assertIn("    allocation 6: Ray tracing 'Lobe guide's 'readback'' 4096 bytes", lines)

    def test_other_labels_in_the_range_are_listed_separately(self):
        readback = TRACE.format(k=6, label="Lobe guide readback", b=8192)
        # The exact newPlacementHeap trace (src/platform/metal/gpu_memory.cpp): category Transient, the heap's label.
        transient = "[INFO] [2026-12-06 19:41:52] /x/src/platform/metal/gpu_memory.cpp:372: GPU allocation 7: Transient 'Transient heap' 268435456 bytes"
        text = "\n".join([LOAD, guide(4), guide(5), readback, transient, event(29, 4, 7, size=2 * 1048576)])
        events, traced, _ = tool.parse(text)
        self.assertEqual(traced[7], ("Transient", "Transient heap", 268435456))
        lines, reasons = tool.judge(events, traced, [], expect_activations=1)
        self.assertEqual(reasons, [])
        self.assertIn("  other allocations in the range (2):", lines)
        self.assertIn("    allocation 7: Transient 'Transient heap' 268435456 bytes", lines)
        self.assertEqual(self.run_log(text, "--expect-activations", "1"), 0)

    def test_an_event_needs_lobe_guide_allocations_with_its_bytes(self):
        surfaces = TRACE.format(k=4, label="DI material surfaces", b=1048576)
        self.assertEqual(self.run_log("\n".join([LOAD, surfaces, event(29, 4, 4, size=1048576)])), 1)  # no 'Lobe guide' in the range
        self.assertEqual(self.run_log("\n".join([LOAD, guide(4), guide(5), event(29, 4, 5, size=3 * 1048576)])), 1)  # bytes differ
        self.assertEqual(self.run_log("\n".join([LOAD, guide(4), guide(5), event(29, 4, 5, size=2 * 1048576)])), 0)

    def test_frame_tagged_trace_lines_parse(self):
        # F16.42 (4ccf292a): `GPU allocation K (frame F): ...`, explicit heaps as `CATEGORY heap 'LABEL'`.
        tagged = "[INFO] [2026-12-07 10:00:00] /x/src/platform/metal/gpu_memory.cpp:170: GPU allocation {k} (frame 29): Ray tracing 'Lobe guide' 1048576 bytes"
        heap = "[INFO] [2026-12-07 10:00:00] /x/src/platform/metal/gpu_memory.cpp:98: GPU allocation 4 (frame 29): placement heap 134217728 bytes"
        explicit = "[INFO] [2026-12-07 10:00:00] /x/src/platform/metal/gpu_memory.cpp:375: GPU allocation 7 (frame 2): Transient heap 'Transient heap' 268435456 bytes"
        text = "\n".join([LOAD, heap, tagged.format(k=5), tagged.format(k=6), explicit, event(29, 4, 6, size=2 * 1048576)])
        events, traced, activations = tool.parse(text)
        self.assertEqual(traced[4], ("placement heap", None, 134217728))
        self.assertEqual(traced[5], ("Ray tracing", "Lobe guide", 1048576))
        self.assertEqual(traced[7], ("Transient heap", "Transient heap", 268435456))
        self.assertEqual(self.run_log(text, "--expect-activations", "1"), 0)

    def test_untraced_run_is_invalid(self):
        self.assertEqual(self.run_log(event(80, 4, 4)), 2)
        self.assertEqual(tool.main(["/nonexistent/run.log"]), 2)


if __name__ == "__main__":
    unittest.main()
