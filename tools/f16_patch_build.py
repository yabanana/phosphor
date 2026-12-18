#!/usr/bin/env python3
"""F16 battery (closure round, attempt 7): build identity, patch trees and prebuilt markers.  Imported by tools/f16_battery.py.

- binary_relevant(path): the repository paths whose change can change the phosphor binary, its metallibs or the test binaries (src, shaders,
  cmake, the CMake files, tests, bench, assets, fixtures, the C/C++ sources and build inputs under tools/).  `.scratch`, docs and the
  Python / shell tools are binary-neutral: a later battery invocation may run on the SAME binary when the tree delta since head.txt is
  binary-neutral (tools/f16_battery.py check_code_paths).
- source_key(git, commit): sha256 of the `git ls-tree -r` lines of the binary-relevant paths: equal keys build equal binaries.
- PatchCache: the patch trees of `patch-run` steps (contract .scratch/f16/closure-a7/patch-run-schema.md).  `<cache>/<commit[:12]>-<patch
  sha256[:12]>/root` is a registered detached worktree of the base commit holding the patched files plus an APFS clone (`cp -cR`, clonefile)
  of the build that compiled them; `build.json` beside it records base commit, source key, patch sha256 and the binary hashes.  Builds run in
  persistent slots `<cache>/slots/s<N>` (worktrees with their own f16-reference build), so every patch after a slot's first is an
  INCREMENTAL Release build (`cmake --build -j 4` under `heavy_lock.py --weight 1`).  A tree of another commit with the same source key and
  patch is cloned instead of built (a binary-neutral delta).
- reuse_marker(...): a marker tree of an earlier battery (attempt 6) at the same commit, cloned and hash-verified instead of rebuilt.

Every external command goes through `run(argv, cwd, timeout) -> (exit, text)`; git commands that touch the shared repository are serialized.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone

NEUTRAL_TOP = (".scratch", "docs", "reports", "research_notes", ".claude", ".github", "legacy")
NEUTRAL_FILES = (".gitignore", "LICENSE")
TOOL_BUILD_DIRS = ("tools/apple-sdk-stubs/", "tools/variant_gen/", "tools/image_diff/", "tools/soc_model/", "tools/particle_resim_cli/",
                   "tools/class_manifest/", "tools/graph_opt/", "tools/meshlet_cook/", "tools/rt_proxy_cook/", "tools/clang-tidy/")
BUILD_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".m", ".mm", ".metal", ".def", ".cmake", ".inc")
BINARIES = ("phosphor", "shaders/phosphor.metallib", "shaders/phosphor-archive.metallib")
BUILD_JOBS = "4"
BUILD_TARGETS = ("all",)
BUILD_TIMEOUT = 3600
GIT_TIMEOUT = 600


def binary_relevant(path):
    """True when a change of `path` (repository-relative, `/`-separated) can change a built binary."""
    top = path.split("/", 1)[0]
    if top in NEUTRAL_TOP or path in NEUTRAL_FILES:
        return False
    if "/" not in path and path.endswith(".md"):
        return False
    if top == "tools":
        return (any(path.startswith(d) for d in TOOL_BUILD_DIRS) or pathlib.PurePosixPath(path).suffix in BUILD_SUFFIXES
                or path.endswith("CMakeLists.txt"))
    return True


def source_key(git, commit):
    code, text = git("ls-tree", "-r", commit)
    if code != 0:
        raise RuntimeError(f"git ls-tree -r {commit} failed: {text.strip()[:200]}")
    lines = [line for line in text.splitlines() if "\t" in line and binary_relevant(line.split("\t", 1)[1])]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_hashes(build):
    """{relative name: sha256} of the three binaries of a build folder; raises when one is missing."""
    build = pathlib.Path(build)
    missing = [name for name in BINARIES if not (build / name).is_file()]
    if missing:
        raise RuntimeError(f"missing in {build}: {' '.join(missing)}")
    return {name: file_sha256(build / name) for name in BINARIES}


def build_argv(phase, holder, tree_root, targets=BUILD_TARGETS):
    """The incremental Release build of a tree's f16-reference folder under the heavy lock's weight 1 (one of its two build slots)."""
    return ["python3", "-I", pathlib.Path(phase) / "tools" / "heavy_lock.py", "run", "--weight", "1", "--holder", holder, "--", "cmake", "--build",
            pathlib.Path(tree_root) / "build" / "f16-reference", "-j", BUILD_JOBS, "--target", *targets]


def default_run(argv, cwd=None, timeout=None, env=None):
    try:
        done = subprocess.run(argv, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
                              env=env)
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout} s: {' '.join(argv)}"
    except OSError as error:
        return 127, f"{type(error).__name__}: {error}"
    return done.returncode, done.stdout


class Tree:
    """The git and copy operations on worktrees of one repository (`phase`)."""

    def __init__(self, phase, run=default_run, log=None, lock=None):
        self.phase, self.run, self.lines = pathlib.Path(phase), run, log if log is not None else []
        self.lock = lock or threading.Lock()

    def cmd(self, argv, cwd=None, timeout=GIT_TIMEOUT, shared=False):
        self.lines.append(f"$ {' '.join(map(str, argv))}" + (f"   (cwd {cwd})" if cwd else ""))
        if shared:
            with self.lock:
                code, text = self.run([str(a) for a in argv], str(cwd) if cwd else None, timeout)
        else:
            code, text = self.run([str(a) for a in argv], str(cwd) if cwd else None, timeout)
        if text.strip():
            self.lines.append(text.rstrip()[-4000:])
        if code != 0:
            raise RuntimeError(f"exit {code}: {' '.join(map(str, argv))}")
        return text

    def git(self, *args, cwd=None):
        return self.cmd(["git", "-C", cwd or self.phase, *args], shared=True)

    def worktree_no_checkout(self, path, commit):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.git("worktree", "add", "--detach", "--no-checkout", path, commit)

    def clone_entries(self, source, target):
        """`cp -cR` (clonefile) of every entry of `source` except `.git` into `target` (symlinks are copied as links).  On Linux (the
        ctest of CI job core-linux and tools/linux_container_check.sh) GNU cp has no -c: `cp -R --reflink=auto` copies (reflinks where the
        file system can), with the same symlink semantics (-R does not dereference)."""
        flags = ["-cR"] if sys.platform == "darwin" else ["-R", "--reflink=auto"]
        for entry in sorted(pathlib.Path(source).iterdir()):
            if entry.name != ".git":
                self.cmd(["cp", *flags, entry, pathlib.Path(target) / entry.name])


def ensure_links(tree_root, phase, main_checkout, input_links, sponza_dir):
    """The links every battery tree needs: build/release -> f16-reference, the phase's input folders, the main checkout's Sponza."""
    root, phase = pathlib.Path(tree_root), pathlib.Path(phase)
    wanted = [(root / "build" / "release", "f16-reference")]
    wanted += [(root / "build" / name, str(phase / "build" / name)) for name in input_links if (phase / "build" / name).exists()]
    wanted.append((root / sponza_dir, str(pathlib.Path(main_checkout) / sponza_dir)))
    for link, target in wanted:
        if link.is_symlink():
            if os.readlink(link) != target:
                raise RuntimeError(f"{link} is a link to {os.readlink(link)}, expected {target}")
        elif link.exists():
            raise RuntimeError(f"{link} is in the way")
        else:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)


class PatchCache:
    def __init__(self, phase, cache_dir, main_checkout, input_links, sponza_dir, run=default_run, holder="battery"):
        self.phase, self.cache, self.run = pathlib.Path(phase), pathlib.Path(cache_dir), run
        self.main_checkout, self.input_links, self.sponza_dir, self.holder = main_checkout, input_links, sponza_dir, holder
        self.lock = threading.Lock()   # git commands on the shared repository, across the prebuild workers

    def folder(self, commit, patch_sha):
        return self.cache / f"{commit[:12]}-{patch_sha[:12]}"

    @staticmethod
    def record(folder):
        try:
            return json.loads((pathlib.Path(folder) / "build.json").read_text())
        except (OSError, ValueError):
            return None

    def verify(self, folder, commit, patch_sha):
        """(ok, why) of a cached tree: its record names this commit and patch and its binaries still hash to the record."""
        record = self.record(folder)
        if record is None:
            return False, f"{folder}/build.json is absent or unreadable"
        if record.get("commit") != commit or record.get("patch_sha256") != patch_sha:
            return False, f"{folder}/build.json names commit {record.get('commit')} patch {record.get('patch_sha256')}"
        try:
            hashes = binary_hashes(pathlib.Path(folder) / "root" / "build" / "release")
        except RuntimeError as error:
            return False, str(error)
        if hashes != record.get("binaries"):
            return False, f"the binaries of {folder} no longer hash to build.json"
        return True, f"cached: {folder} (phosphor {hashes['phosphor'][:16]}...)"

    def _write(self, folder, data):
        (pathlib.Path(folder) / "build.json").write_text(json.dumps(data, indent=2) + "\n")

    def _slot(self, tree, index, commit):
        slot = self.cache / "slots" / f"s{index}"
        if not (slot / ".git").exists():
            slot.parent.mkdir(parents=True, exist_ok=True)
            tree.git("worktree", "add", "--detach", slot, commit)
        else:
            tree.git("checkout", "-q", "-f", "--detach", commit, cwd=slot)
            tree.git("clean", "-q", "-fd", cwd=slot)   # untracked files of an earlier patch; ignored ones (build/, links) stay
        if not (slot / "CMakeUserPresets.json").is_file():
            tree.cmd(["python3", "-I", slot / "tools" / "f16_user_presets.py", "--worktree", slot], cwd=slot)
        if not (slot / "build" / "f16-reference" / "build.ninja").is_file():
            tree.cmd(["cmake", "--preset", "f16-reference"], cwd=slot, timeout=BUILD_TIMEOUT)
        ensure_links(slot, self.phase, self.main_checkout, self.input_links, self.sponza_dir)
        return slot

    def _apply(self, tree, tree_root, patch):
        # the slots are reused across patches and a checkout does not reset build/f16-reference/CMakeCache.txt: a forced cache entry would
        # outlive its patch (option() keeps a cached value), so a patch sets a normal variable instead (bat3, the denoised-factory patch)
        forced = [line for line in pathlib.Path(patch).read_text(errors="replace").splitlines()
                  if line.startswith("+") and not line.startswith("+++") and re.search(r"\bCACHE\b.*\bFORCE\b", line)]
        if forced:
            raise RuntimeError(f"{patch}: a patch must not force a CMake CACHE entry (it would persist in the reused slot's CMakeCache.txt "
                               f"for later patches): {forced[0][1:].strip()}")
        tree.git("apply", "--check", patch, cwd=tree_root)
        tree.git("apply", patch, cwd=tree_root)

    def ensure(self, commit, patch, patch_sha, slot_index=0, source=None, log=None):
        """The verified patch tree of (commit, patch): cached, cloned from a tree of the same source key, or built in a slot.  Returns
        (folder, how); raises RuntimeError when the patch does not apply or the build fails.  Every command and its output go to `log`."""
        tree = Tree(self.phase, self.run, log if log is not None else [], self.lock)
        patch = pathlib.Path(patch)
        if file_sha256(patch) != patch_sha:
            raise RuntimeError(f"{patch}: sha256 {file_sha256(patch)} differs from the recorded {patch_sha}")
        folder = self.folder(commit, patch_sha)
        ok, why = self.verify(folder, commit, patch_sha)
        if ok:
            return folder, why
        if (folder / "root").exists() or (folder / "build.json").exists():
            raise RuntimeError(f"{folder} exists but does not verify ({why}): remove it by hand (the battery never deletes)")
        key = source or source_key(lambda *a: (0, tree.git(*a)), commit)
        sibling = next((f for f in sorted(self.cache.glob(f"*-{patch_sha[:12]}")) if f != folder and (r := self.record(f))
                        and r.get("source_key") == key and self.verify(f, r.get("commit"), patch_sha)[0]), None)
        started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # the key folder is created only once its contents exist (a failed apply or build leaves no folder that blocks a re-run)
        if sibling is not None:   # a binary-neutral delta: the same sources, the same binaries
            tree.worktree_no_checkout(folder / "root", commit)
            tree.clone_entries(sibling / "root", folder / "root")
            tree.git("reset", "-q", "--hard", cwd=folder / "root")
            tree.git("clean", "-q", "-fd", cwd=folder / "root")   # files the sibling's patch added
            self._apply(tree, folder / "root", patch)
            hashes = binary_hashes(folder / "root" / "build" / "release")
            if hashes != self.record(sibling)["binaries"]:
                raise RuntimeError(f"the clone of {sibling} does not hash to its record")
            how = f"cloned from {sibling.name} (same source key {key[:12]}, binary-neutral delta)"
        else:
            slot = self._slot(tree, slot_index, commit)
            self._apply(tree, slot, patch)
            tree.cmd(build_argv(self.phase, f"{self.holder}:patch-{patch_sha[:8]}", slot), cwd=slot, timeout=BUILD_TIMEOUT)
            hashes = binary_hashes(slot / "build" / "release")
            tree.worktree_no_checkout(folder / "root", commit)
            tree.clone_entries(slot, folder / "root")
            tree.git("reset", "-q", cwd=folder / "root")
            if binary_hashes(folder / "root" / "build" / "release") != hashes:
                raise RuntimeError(f"the clone of slot s{slot_index} does not hash to the slot's build")
            how = f"built in slot s{slot_index} (incremental Release build) and cloned"
        status = tree.git("status", "--porcelain", cwd=folder / "root")   # the patched files (modified and added): the patch's footprint
        self._write(folder, {"commit": commit, "source_key": key, "patch": str(patch), "patch_sha256": patch_sha, "binaries": hashes,
                             "how": how, "started_utc": started, "status": [line for line in status.splitlines() if line.strip()]})
        return folder, how


def reuse_marker(tree, name, commit, reuse_dir, target_root, record_dir):
    """Clone attempt-N's marker tree `<reuse_dir>/markers/<name>/root` when it is a worktree at `commit` whose binary.sha256 still verifies;
    the copy's hashes must equal the record.  Writes `<record_dir>/binary.sha256` (the copy's paths) and `prebuilt.json`.  Returns the text."""
    source = pathlib.Path(reuse_dir) / "markers" / name
    src_root, src_record = source / "root", source / "binary.sha256"
    if not src_record.is_file() or not (src_root / ".git").exists():
        raise RuntimeError(f"{source}: no marker tree or binary.sha256 to reuse")
    head = tree.git("rev-parse", "HEAD", cwd=src_root).strip()
    if head != commit:
        raise RuntimeError(f"{src_root} is at {head}, the marker commit is {commit}")
    entries = []
    for line in src_record.read_text().splitlines():
        sha, _, path = line.partition("  ")
        if not path or file_sha256(path) != sha:
            raise RuntimeError(f"{src_record}: {path or line!r} no longer hashes to its record")
        entries.append((sha, path))
    tree.worktree_no_checkout(target_root, commit)
    tree.clone_entries(src_root, target_root)
    tree.git("reset", "-q", cwd=target_root)
    real_src, real_dst = os.path.realpath(src_root), os.path.realpath(target_root)
    lines = []
    for sha, path in entries:
        if not path.startswith(real_src + "/"):
            raise RuntimeError(f"{src_record}: {path} lies outside {real_src}")
        copy = real_dst + path[len(real_src):]
        if file_sha256(copy) != sha:
            raise RuntimeError(f"{copy} does not hash to {src_record}")
        lines.append(f"{sha}  {copy}")
    record_dir = pathlib.Path(record_dir)
    record_dir.mkdir(parents=True, exist_ok=True)
    target = record_dir / "binary.sha256"
    if target.exists():
        raise RuntimeError(f"{target} exists (the battery never overwrites its record)")
    target.write_text("\n".join(lines) + "\n")
    (record_dir / "prebuilt.json").write_text(json.dumps({"marker": name, "commit": commit, "reused_from": str(source), "hashes": lines,
                                                          "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=2) + "\n")
    return f"marker {name}: reused {source} at {commit} ({len(lines)} files, hashes identical)"
