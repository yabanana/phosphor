"""Writer commands never need a real compiler or a GPU in these tests."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import writer_guard as writer


class WriterGuard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(folder.name)
        self.parser = argparse.ArgumentParser(allow_abbrev=False)
        writer.add_arguments(self.parser)
        Path("tools").mkdir()
        Path("tools/heavy_lock.py").touch()
        Path("cmake").mkdir()
        Path("CMakeLists.txt").write_text("set(PHOSPHOR_GPU_EXECUTABLES phosphor\n  spike)\n")
        Path("cmake/App.cmake").write_text("add_executable(phosphor main.cpp)\nadd_executable(spike spike.cpp)\n")
        self.guard = Path("src/app/no_gpu_run_guard.cpp")
        self.guard.parent.mkdir(parents=True)
        self.guard.write_bytes((Path(__file__).resolve().parents[3] / self.guard).read_bytes())
        self.build = Path("build/quality-writer")
        self.cache = self.build / "CMakeCache.txt"
        self.graph = self.build / "build.ninja"
        self.binary = self.build / "phosphor"
        self.process = patch("writer_guard.subprocess.run", return_value=subprocess.CompletedProcess([], 0, ""))
        self.call = self.process.start()
        self.addCleanup(self.process.stop)

    def invoke(self, *args):
        report = writer.run(self.parser.parse_args(args))
        json.dumps(report)
        return report

    def configure(self, app="ON", guard="ON"):
        self.build.mkdir(parents=True, exist_ok=True)
        self.cache.write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={Path.cwd()}\n"
                              f"CMAKE_CACHEFILE_DIR:INTERNAL={self.build.resolve()}\n"
                              "CMAKE_GENERATOR:INTERNAL=Ninja\n"
                              f"PHOSPHOR_BUILD_APP:BOOL={app}\nPHOSPHOR_NO_GPU_RUN:BOOL={guard}\n")
        ninja = "build image_diff: CXX_EXECUTABLE_LINKER__image_diff_Release main.o\n"
        if app == "ON":
            for name in ("phosphor", "spike"):
                obj = f"CMakeFiles/{name}.dir/src/app/no_gpu_run_guard.cpp.o"
                ninja += f"build {obj}: CXX_COMPILER__{name}_Release {self.guard.resolve()} || order\n"
                ninja += f"build {name}: CXX_EXECUTABLE_LINKER__{name}_Release main.o {obj} | lib.a || deps\n"
        self.graph.write_text(ninja)

    def test_check_is_read_only_even_when_absent(self):
        self.assertEqual(self.invoke("check")["status"], "incomplete")
        self.assertFalse(self.build.exists())
        self.configure()
        self.assertEqual(writer.inspect_build(self.build)["status"], "pass")
        self.call.assert_not_called()

    def test_cache_identity_option_and_type(self):
        for old, new in (("=ON", "=OFF"), ("=Ninja", "=Xcode"), ("HOME_DIRECTORY:", "OTHER:"),
                         ("CACHEFILE_DIR:INTERNAL=", "CACHEFILE_DIR:INTERNAL=/other"),
                         ("NO_GPU_RUN:BOOL", "NO_GPU_RUN:UNINITIALIZED"),
                         ("NO_GPU_RUN:BOOL=ON", "NO_GPU_RUN:BOOL=OFF\nPHOSPHOR_NO_GPU_RUN:BOOL=ON")):
            with self.subTest(old=old), patch.dict(os.environ, PHOSPHOR_NO_GPU_RUN="1"):
                self.configure()
                self.cache.write_text(self.cache.read_text().replace(old, new))
                self.graph.touch()
                self.assertEqual(self.invoke("check")["status"], "fail")

    def test_each_target_must_link_own_guard_as_explicit_input(self):
        obj = "CMakeFiles/spike.dir/src/app/no_gpu_run_guard.cpp.o"
        for replacement in ("", "|| " + obj, "| " + obj, obj + ".fake", obj.replace("spike", "phosphor")):
            with self.subTest(replacement=replacement):
                self.configure()
                self.graph.write_text(self.graph.read_text().replace("main.o " + obj, "main.o " + replacement))
                result = self.invoke("check")
                self.assertEqual(result["status"], "fail")
                self.assertIn("spike", result["findings"][0]["message"])

    def test_empty_guard_or_message_without_exit_never_passes(self):
        source = self.guard.read_bytes()
        mutant = source.replace(b"_exit(97);", b"return;")
        self.assertNotEqual(mutant, source)
        self.assertIn(b"writer build: GPU runs forbidden", mutant)
        for data in (b"", mutant):
            with self.subTest(size=len(data)):
                self.guard.write_bytes(data)
                self.configure()
                result = self.invoke("check")
                self.assertEqual(result["status"], "fail")
                self.assertIn("SHA-256", result["reason"])
                self.assertEqual(self.invoke("build", "--execute")["status"], "fail")
        self.call.assert_not_called()

    def test_guard_object_must_come_from_checkout_source(self):
        self.configure()
        self.graph.write_text(self.graph.read_text().replace(str(self.guard.resolve()), "/other/guard.cpp"))
        self.assertEqual(self.invoke("check")["status"], "fail")

    def test_reject_stale_graph_and_changed_target_list(self):
        self.configure()
        os.utime(self.graph, (1, 1))
        self.assertNotEqual(self.invoke("check")["status"], "pass")
        self.configure()
        Path("cmake/App.cmake").write_text("add_executable(other other.cpp)\n")
        self.graph.touch()
        self.assertNotEqual(self.invoke("check")["status"], "pass")

    def test_portable_tree_must_have_no_gpu_edges_or_old_binary(self):
        self.configure(app="OFF", guard="OFF")
        self.assertEqual(self.invoke("check")["status"], "pass")
        self.binary.write_bytes(b"old renderer")
        self.assertEqual(self.invoke("check")["status"], "fail")
        self.binary.unlink()
        self.configure()
        self.cache.write_text(self.cache.read_text().replace("APP:BOOL=ON", "APP:BOOL=OFF"))
        self.graph.touch()
        self.assertEqual(self.invoke("check")["status"], "fail")
        self.graph.write_text("# empty\n")
        self.assertNotEqual(self.invoke("check")["status"], "pass")

    def test_existing_binary_checked_without_execution(self):
        self.configure()
        header = bytes.fromhex("cffaedfe 0c000001 00000000 02000000") + bytes(16)
        marker = b"writer build: GPU runs forbidden (PHOSPHOR_NO_GPU_RUN)\n\0"
        self.binary.write_bytes(header)
        self.binary.chmod(0o755)
        self.assertEqual(self.invoke("check")["status"], "fail")
        self.binary.write_bytes(marker)
        self.assertEqual(self.invoke("check")["status"], "fail")
        self.binary.write_bytes(header + marker)
        self.assertEqual(self.invoke("check")["status"], "pass")
        os.utime(self.binary, (1, 1))
        self.assertNotEqual(self.invoke("check")["status"], "pass")
        self.call.assert_not_called()

    def test_reject_symlinks_and_wrong_output(self):
        self.configure()
        alias = Path("build/alias")
        alias.symlink_to(self.build.resolve())
        self.assertNotEqual(self.invoke("check", "--build-dir", str(alias))["status"], "pass")
        for path in (self.binary, self.graph, self.cache):
            if path.exists():
                path.unlink()
            path.symlink_to("missing")
            self.assertNotEqual(self.invoke("check")["status"], "pass")
            self.assertNotEqual(self.invoke("configure", "--execute")["status"], "pass")
            path.unlink()
            self.configure()
        for folder in ("build/release", "build/../build/quality-writer", "../outside"):
            self.assertNotEqual(self.invoke("build", "--execute", "--build-dir", folder)["status"], "pass")
        self.call.assert_not_called()

    def test_no_writes_through_symlinked_guard_object(self):
        self.configure()
        (self.build / "CMakeFiles").symlink_to("../aliased", target_is_directory=True)
        self.assertEqual(self.invoke("build", "--execute")["status"], "fail")
        self.call.assert_not_called()

    def test_portable_request_cannot_accept_app_tree(self):
        self.configure()
        self.assertEqual(self.invoke("check", "--portable", "--build-dir", str(self.build))["status"], "fail")

    def test_plan_is_locked_offline_and_explicit(self):
        for flags, app in (([], "ON"), (["--portable"], "OFF")):
            plan = self.invoke("build", *flags)
            self.assertEqual(plan["status"], "planned")
            configure, build = [shlex.split(step["command"]) for step in plan["steps"]]
            self.assertIn("-DPHOSPHOR_NO_GPU_RUN=ON", configure)
            self.assertIn("-DPHOSPHOR_BUILD_APP=" + app, configure)
            self.assertIn("-DFETCHCONTENT_FULLY_DISCONNECTED=ON", configure)
            for cmd in (configure, build):
                self.assertEqual(cmd.count("tools/heavy_lock.py"), 1)
                self.assertEqual(cmd[cmd.index("--weight") + 1], "1")
            self.assertIn("--build", build)
        self.call.assert_not_called()
        self.assertFalse(Path("build").exists())

    def test_tests_get_an_interpreter_that_outlives_the_environment_of_the_tool(self):
        lasting, temporary = Path("lasting").resolve(), Path("environment/python3").absolute()
        lasting.touch()
        temporary.parent.mkdir()
        temporary.symlink_to(lasting)
        with patch("writer_guard.sys.executable", str(temporary)):
            configure = shlex.split(self.invoke("configure")["steps"][0]["command"])
        self.assertIn(f"-DPYTHON3_EXECUTABLE={lasting}", configure)

    def test_offline_preset_cannot_override_the_guard_or_output_directory(self):
        variables = {"FETCHCONTENT_SOURCE_DIR_GLM": "/offline/glm", "PHOSPHOR_NO_GPU_RUN": "OFF",
                     "PHOSPHOR_METAL_TOOLCHAIN_DIR": "/offline/Metal SDK.xctoolchain",
                     "CMAKE_RUNTIME_OUTPUT_DIRECTORY": "/other"}
        presets = [{"name": "f16-deps", "cacheVariables": variables}]
        Path("CMakeUserPresets.json").write_text(json.dumps({"configurePresets": presets}))
        cmd = self.invoke("configure")["steps"][0]["command"]
        self.assertIn("-DFETCHCONTENT_SOURCE_DIR_GLM=/offline/glm", cmd)
        self.assertIn("-DPHOSPHOR_METAL_TOOLCHAIN_DIR=/offline/Metal SDK.xctoolchain", shlex.split(cmd))
        self.assertNotIn("PHOSPHOR_NO_GPU_RUN=OFF", cmd)
        self.assertNotIn("/other", cmd)
        with patch.dict(os.environ, F16_HEAVY_LOCK_DIR="elsewhere"):
            self.assertEqual(self.invoke("build", "--execute")["status"], "fail")
        self.call.assert_not_called()

    def test_failed_configure_never_builds(self):
        self.call.return_value = subprocess.CompletedProcess([], 3, "configure error")
        result = self.invoke("build", "--execute")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["steps"][0]["exit"], 3)
        self.assertEqual(self.call.call_count, 1)

    def test_no_build_on_missing_guard_or_lock(self):
        self.assertNotEqual(self.invoke("build", "--execute")["status"], "pass")
        self.assertEqual(self.call.call_count, 1)
        self.call.reset_mock()
        self.configure(guard="OFF")
        self.assertEqual(self.invoke("build", "--execute")["status"], "fail")
        self.configure()
        Path("tools/heavy_lock.py").unlink()
        self.assertNotEqual(self.invoke("build", "--execute")["status"], "pass")
        self.call.assert_not_called()

    def test_execution_verifies_each_step_and_final_outputs(self):
        def simulate(cmd, **kwargs):
            if "--build" not in cmd:
                self.configure()
            else:
                self.binary.write_bytes(bytes.fromhex("cffaedfe 0c000001 00000000 02000000") + bytes(16)
                                        + b"writer build: GPU runs forbidden (PHOSPHOR_NO_GPU_RUN)\n\0")
                self.binary.chmod(0o755)
                (self.build / "spike").write_bytes(self.binary.read_bytes())
                (self.build / "spike").chmod(0o755)
            return subprocess.CompletedProcess(cmd, 0, "")
        self.call.side_effect = simulate
        result = self.invoke("build", "--execute")
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["metrics"]["guarded_links"], 2)
        self.assertEqual(result["metrics"]["binaries_checked"], 2)

    def test_recheck_after_successful_commands(self):
        self.configure()
        self.assertEqual(self.invoke("configure", "--execute")["status"], "pass")
        self.call.reset_mock()
        self.assertNotEqual(self.invoke("build", "--execute")["status"], "pass")
        self.assertEqual(self.call.call_count, 2)
