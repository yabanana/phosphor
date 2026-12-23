"""Offline ticket 07 evidence. No renderer or code from a checked revision is run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import identity


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def digest(data):
    return sha256(data).hexdigest()


class Identity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parser = argparse.ArgumentParser()
        identity.add_arguments(self.parser)
        self.path = self.root / "manifest.json"
        # No dependency on the caller's checkout depth or HEAD.
        self.origin, self.base, self.gap, self.tip = (letter * 40 for letter in "abcd")
        self.sources = [self.tip, self.base]
        git = patch.object(identity, "_git", self.git)
        git.start()
        self.addCleanup(git.stop)
        self.links = [dict(commit=commit, parent=parent, ticket="07", build="Release", layers={}, changed=[],
                           files={name: "a" * 64 for name in identity.OUTPUTS})
                      for commit, parent in ((self.base, self.origin), (self.tip, self.base))]
        self.args = ["--manifest", str(self.path), "--commit", self.tip]

    def git(self, operation, *args):
        if operation == "rev-parse":
            ref = args[-1].removesuffix("^{commit}")
            if ref not in (self.origin, self.base, self.gap, self.tip):
                raise ValueError("Cannot read local Git evidence")
            return ref
        self.assertEqual(operation, "rev-list")
        if args == ("--parents", "-1", self.base):
            return f"{self.base} {self.origin}"
        self.assertEqual(args[:3], ("--first-parent", self.tip, "^" + self.origin))
        if args[3:]:
            self.assertEqual(args[3:], ("--", "src", "shaders"))
            return "\n".join(self.sources)
        return "\n".join([self.tip, self.gap, self.base])

    def check(self, status, reason="", *options):
        write(self.path, self.links)
        result = identity.run(self.parser.parse_args([*self.args, *options]))
        self.assertEqual(result["status"], status, result)
        self.assertIn(reason, str(result["findings"]))
        return result

    def test_chain_alone_does_not_attest_captures(self):
        self.check("incomplete", "capture")
        self.check("fail", "commit", "--commit", self.base)
        self.check("fail", "parent", "--parent", self.origin)

    def test_both_links_missing_same_case(self):
        for link in self.links:
            del link["files"]["f16/sponza-d2.png"]
        self.check("fail", "sponza-d2.png")

    def test_gap_in_first_parent_history(self):
        self.check("incomplete", "capture")
        self.sources.insert(1, self.gap)
        self.check("fail", "Missing link for source or shader")

    def test_bad_chain_and_untrusted_paths(self):
        self.links[1]["parent"] = self.origin
        self.check("fail", "Wrong parent")
        self.links[1]["parent"] = self.base
        self.links[0]["files"]["../../outside"] = "0" * 64
        self.check("fail", "unexpected output")
        del self.links[0]["files"]["../../outside"]
        self.links[0]["files"]["resize/frame.png"] = "invalid"
        self.check("incomplete", "Invalid digest")

    def test_git_ancestry_and_unresolvable_commit(self):
        self.links[0]["parent"] = self.tip
        self.check("fail", "first link parent")
        self.links[0]["parent"] = self.origin
        self.check("incomplete", "local Git", "--commit", "0" * 40)

    def capture(self, side, link):
        root = self.root / side
        build = self.root / (side + "-build")
        (build / "shaders").mkdir(parents=True)
        app, library = build / "phosphor", build / "shaders/phosphor.metallib"
        app.write_bytes(side.encode())
        library.write_bytes(b"shaders")
        self.args.extend(["--" + side, str(root), "--" + side + "-binary", str(app)])
        write(root / "run.json", {k: link[k] for k in ("commit", "build", "layers")})
        shared = dict(commit=link["commit"], tracked_patch_sha256=digest(b""), untracked_sources={}, passed=True,
                      signal=None, timed_out=False, failures=[], validation_env=dict(MTL_DEBUG_LAYER=None,
                                                                                   MTL_SHADER_VALIDATION=None))
        write(root / "f16.log.status.json", dict(shared, returncode=0, expected_exit=0, exit_marker=None,
              command=["zsh", "/tools/f16_exact.sh", str(build), str(root / "f16")]))
        (root / "f16.log").write_text("".join(f"{case} ok 0 validation-or-error lines; EXIT 0\n"
                                              for case in identity.LINEAR))
        for case in identity.PAIRS + identity.SINGLES:
            folder = root / case
            rc = int(case == "meshlet-overflow")
            write(folder / "log.txt.status.json", dict(shared, returncode=rc, expected_exit=rc, exit_marker=rc,
                  command=[str(app), *identity._arguments(case, folder)], binary_sha256=digest(app.read_bytes()),
                  artifacts={str(p): digest(p.read_bytes()) for p in (app, library)}))
            log = ""
            if rc:
                log = "".join(f"MESHLETS frame {i} | history valid (generation 1, last reset: scene) | candidates 0 "
                              "| ambiguous A 0 B 0 | occluded B 0 | FAIL | overflow: overflow 1 gate 1 (capacity 0); \n"
                              for i in range(31))
                log += "MESHLETS checks 31 | failures 31 | FAIL\n"
            (folder / "log.txt").write_text(log + f"EXIT {rc}\n")
            if case in identity.PAIRS:
                (folder / "trace.csv").write_text("kind,index,flags\n" + "".join(
                    f"frame,{i},{4 if i == 0 else 0}\n" for i in range(32)))
        for name in sorted(link["files"]):
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            case = name.split("/")[0]
            if file.suffix == ".png":
                Image.new("RGB", (1, 1)).save(file)
                if case in identity.PAIRS:
                    frame = int(file.stem.split("-")[1])
                    write(file.with_suffix(".json"), dict(frame=frame, submitted_frame=frame, camera_cut=False,
                          history_reset=False, view=0, reference_samples=1, jitter=[0, 0], input_width=1, input_height=1))
            elif file.suffix == ".dot":
                file.write_bytes(b"digraph RenderGraph {}")
            elif file.suffix == ".pfm":
                file.write_bytes(b"PF\n1 1\n-1.0\n" + bytes(12))
                file.with_suffix(".log").write_text("EXIT 0\n")
            else:
                graph = dict(passes=2, render_passes=1, barriers=1, memoryless=0, dram_bytes=42, heap_bytes=3)
                write(file, dict(schema_version=5, width=1, height=1, frames=32 if case in identity.PAIRS else 1,
                      bench=case, ui=False, vsync=False, gpu_timing=False, gpu_timing_unfused=False, device="test",
                      gpu_allocations=0, graph=graph, meshlets=dict(checks=31, check_failures=31, overflow_frames=1)
                      if case == "meshlet-overflow" else dict(checks=0, check_failures=0, overflow_frames=0)))
                counters = {"gpu_allocations": 0, "timed units": [], **{"graph." + k: v for k, v in graph.items()}}
                link["files"][name] = digest(json.dumps(counters, sort_keys=True).encode())
                continue
            link["files"][name] = digest(file.read_bytes())
        return root

    def pair(self):
        self.before = self.capture("before", self.links[0])
        self.after = self.capture("after", self.links[1])

    def test_full_capture_and_bad_freeze_commit(self):
        self.pair()
        self.assertEqual(self.check("pass")["metrics"]["files_per_link"], 76)
        write(self.after / "run.json", dict(commit=self.base, build="Release", layers={}))
        self.check("fail", "run.json: commit")

    def test_changed_must_match_manifest_and_authorization(self):
        self.pair()
        name = "bench1/graph.dot"
        file = self.after / name
        file.write_text("digraph RenderGraph { A }")
        self.check("fail", "digest differs")
        self.links[-1]["files"][name] = digest(file.read_bytes())
        self.check("fail", "Declared changes")
        self.links[-1]["changed"] = [name]
        self.check("fail", "--changed")
        self.check("pass", "", "--changed", name)

    def test_false_pass_in_process_and_log(self):
        self.pair()
        path = self.after / "bench1/log.txt.status.json"
        status = json.loads(path.read_text())
        for field, wrong in (("expected_exit", 1), ("returncode", False), ("signal", 9), ("timed_out", True),
                             ("exit_marker", 1), ("failures", ["failed"]), ("commit", self.base)):
            with self.subTest(field=field):
                write(path, dict(status, **{field: wrong}))
                self.check("fail", "contradictory " + field)
        write(path, status)
        log = self.after / "bench1/log.txt"
        for text in ("PASS\n", "EXIT 1\nEXIT 0\n", "EXIT 0\nlate output\n"):
            log.write_text(text)
            self.check("fail", "EXIT")
        log.write_text("Shader Validation Error\nEXIT 0\n")
        self.check("fail", "error in log")

    def test_wrong_binary_or_cached_frame(self):
        self.pair()
        (self.root / "after-build/phosphor").write_bytes(b"stale")
        self.check("fail", "archived binary")
        path = self.after / "bench1/trace.csv"
        path.write_text(path.read_text().replace("frame,31,0", "frame,31,4"))
        self.check("fail", "cached frame 31")

    def test_case_missing_from_both_directories(self):
        self.pair()
        for root in (self.before, self.after):
            (root / "bench1/graph.dot").unlink()
        self.check("fail", "bench1/graph.dot")

    def test_unrelated_negative_control_and_missing_f16_marker(self):
        self.pair()
        (self.after / "meshlet-overflow/log.txt").write_text("unrelated failure\nEXIT 1\n")
        self.check("fail", "expected meshlet overflow")
        (self.before / "f16/grid-sky.log").write_text("PASS\n")
        self.check("fail", "EXIT")

    def test_only_the_forced_meshlet_overflow_is_permitted(self):
        self.pair()
        path = self.after / "meshlet-overflow/log.txt"
        original = path.read_text()
        for old, new in (("(capacity 0);", "(capacity 0); joint gate: invalid ranges;"),
                         ("gate 1", "gate 0"), ("overflow: overflow", "overflow skip: not served"),
                         ("frame 29 ", "frame 28 "), ("failures 31", "failures 32"), ("checks 31", "checks 30")):
            with self.subTest(new=new):
                path.write_text(original.replace(old, new, 1))
                self.check("fail", "expected meshlet overflow")

    def test_meshlet_report_includes_warmup_checks_but_only_measured_overflows(self):
        self.pair()
        path = self.before / "meshlet-overflow/report.json"
        report = json.loads(path.read_text())
        for field, value in (("checks", 1), ("check_failures", 32), ("check_failures", 1),
                             ("overflow_frames", 31), ("overflow_frames", True)):
            with self.subTest(field=field, value=value):
                write(path, dict(report, meshlets=dict(report["meshlets"], **{field: value})))
                self.check("fail", field)

    def test_missing_archive_incomplete_and_duplicate_input_rejected(self):
        self.pair()
        self.args = self.args[:-2]
        self.check("incomplete", "archived binaries")
        self.check("incomplete", "distinct", "--after", str(self.before))

    def test_no_traversal_or_recorded_command_execution(self):
        self.pair()
        path = self.before / "bench3/log.txt.status.json"
        status = json.loads(path.read_text())
        write(path, dict(status, command=["/do/not/run"]))
        self.check("fail", "wrong command")
        path.unlink()
        path.symlink_to(self.after / "bench3/log.txt.status.json")
        self.check("incomplete", "Symlink")

    def test_counter_digest_ignores_timing_only(self):
        self.pair()
        path = self.after / "resize/report.json"
        report = json.loads(path.read_text())
        report["frame_ms"] = 17.5
        write(path, report)
        self.check("pass")
        report["graph"]["barriers"] += 1
        write(path, report)
        self.check("fail", "digest differs")

    def test_edited_or_untracked_sources_and_f16_summary(self):
        self.pair()
        path = self.before / "f16.log"
        path.write_text(path.read_text() + "sponza-d2 FAILED (exit 1)\n")
        self.check("fail", "F16 summary")
        path = self.before / "bench3/log.txt.status.json"
        status = json.loads(path.read_text())
        for fields in ({"tracked_patch_sha256": "f" * 64}, {"untracked_sources": {"src/other.h": "f" * 64}}):
            write(path, dict(status, **fields))
            self.check("fail", "modified working tree")
