"""The launched binary's real identity, backends and commit/patch provenance.

A `--backend metal` label on a CPU-only binary, or a pinned commit copied from an unrelated checkout, is
exactly the kind of claim these checks reject.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import runtime_identity as ri  # noqa: E402

CPU_DEVICES = "Available devices:\n  (none)"
METAL_DEVICES = ("Available devices:\n  MTL0: Apple M1 Max (49152 MiB, 49151 MiB free)\n"
                 "  BLAS: Accelerate (0 MiB, 0 MiB free)")
CUDA_DEVICES = "Available devices:\n  CUDA0: NVIDIA RTX A2000 (6138 MiB, 5900 MiB free)"


class TestDeviceProbe(unittest.TestCase):
    def test_devices_are_parsed_from_the_real_output_shapes(self):
        self.assertEqual(ri.parse_devices(CPU_DEVICES), [])
        self.assertEqual(ri.parse_devices(METAL_DEVICES), ["MTL0", "BLAS"])
        self.assertEqual(ri.parse_devices(CUDA_DEVICES), ["CUDA0"])

    def test_a_cpu_only_binary_cannot_satisfy_metal_or_cuda(self):
        for backend in ("metal", "cuda"):
            with self.subTest(backend=backend):
                ok, reason = ri.backend_is_available(backend, ri.parse_devices(CPU_DEVICES))
                self.assertFalse(ok)
                self.assertIn("no devices at all", reason)
                self.assertIn("scripts/build_llama.py", reason)

    def test_a_metal_binary_satisfies_metal_but_not_cuda(self):
        devices = ri.parse_devices(METAL_DEVICES)
        self.assertTrue(ri.backend_is_available("metal", devices)[0])
        self.assertFalse(ri.backend_is_available("cuda", devices)[0])

    def test_cpu_never_needs_an_accelerator_device(self):
        for text in (CPU_DEVICES, METAL_DEVICES, CUDA_DEVICES):
            self.assertTrue(ri.backend_is_available("cpu", ri.parse_devices(text))[0])

    def test_probe_uses_the_selected_binary(self):
        seen = []

        def runner(args, timeout=None):
            seen.append([str(a) for a in args])
            return METAL_DEVICES
        result = ri.probe_devices("/path with spaces/llama-server", runner=runner)
        self.assertEqual(seen, [["/path with spaces/llama-server", "--list-devices"]])
        self.assertEqual(result["devices"], ["MTL0", "BLAS"])

    def test_a_binary_that_cannot_run_reports_no_devices_instead_of_raising(self):
        self.assertEqual(ri.run_tool(["/nonexistent/llama-server", "--version"]), "")


class ProvenanceCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 runtime id ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        (self.repo / "manifests").mkdir(parents=True)
        (self.repo / "patches/llama.cpp").mkdir(parents=True)
        self.commit = "6" * 40
        (self.repo / "manifests/models.json").write_text(json.dumps({"llama_cpp_commit": self.commit}))
        self.patch_file = self.repo / "patches/llama.cpp/0001-mtmd-stage-timing.patch"
        self.patch_file.write_text("diff --git a/tools/server/x.cpp b/tools/server/x.cpp\n")
        self.patch_sha = ri.sha256_file(self.patch_file)
        self.binary = self.root / "build dir" / "bin" / "llama-server"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"fake llama-server")
        self.binary_sha = ri.sha256_file(self.binary)

    def describe(self, **kwargs):
        """Commit/patch/version logic with stubbed git calls.

        These fixtures have no real Git objects and a placeholder patch file, so the source-content
        comparison is stubbed out here; it has its own end-to-end coverage against a real repository in
        TestRealCheckout.
        """
        kwargs.setdefault("probe", False)
        with patch.object(ri, "patched_source_problems", return_value=[]):
            return ri.describe_runtime(self.repo, self.binary, **kwargs)

    def git_runner(self, commit=None, status=""):
        def runner(args, timeout=None):
            args = [str(a) for a in args]
            if "rev-parse" in args:
                return commit or self.commit
            if "status" in args:
                return status
            return ""
        return runner

    def with_version(self, version, commit=None, status=""):
        """A runner that answers both git queries and the binary's own --version probe."""
        inner = self.git_runner(commit=commit, status=status)

        def runner(args, timeout=None):
            args = [str(a) for a in args]
            if "--version" in args:
                return version
            return inner(args, timeout=timeout)
        return runner


class TestProvenance(ProvenanceCase):
    def test_a_checkout_at_the_pinned_commit_with_the_patch_is_verified(self):
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(runner=self.git_runner())
        self.assertTrue(record["verified"], record["reasons"])
        self.assertEqual(record["commit"], self.commit)
        self.assertEqual(record["source"], "git_checkout")
        self.assertEqual(record["binary"]["sha256"], self.binary_sha)

    def test_a_checkout_at_another_commit_is_not_verified(self):
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(runner=self.git_runner(commit="a" * 40))
        self.assertFalse(record["verified"])
        self.assertIn("is not the pinned", record["reasons"][0])

    def test_a_version_string_reporting_another_commit_is_rejected(self):
        """A stale or foreign binary in a correct checkout must not pass as the pinned runtime."""
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(runner=self.with_version("version: 0.7.0-dev (build 1, commit deadbee)"))
        self.assertFalse(record["verified"])
        self.assertIn("--version reports commit deadbee", record["reasons"][0])
        self.assertEqual(record["version_commit"], "deadbee")

    def test_the_short_version_commit_of_the_pinned_build_agrees(self):
        (self.binary.parent.parent / ".git").mkdir()
        short = self.commit[:7]
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(
                runner=self.with_version(f"version: 0.7.0-dev (build 1, commit {short})"))
        self.assertTrue(record["verified"], record["reasons"])
        self.assertEqual(record["version_commit"], short)

    def test_a_version_without_a_commit_is_noted_not_treated_as_proof(self):
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(runner=self.with_version("llama-server (no commit here)"))
        self.assertIsNone(record["version_commit"])
        self.assertIn("could not confirm", record["version_commit_note"])
        self.assertTrue(record["verified"])  # the checkout still establishes commit + patch
        self.assertEqual(record["provenance_strength"],
                         "source_checkout_inferred_not_binary_attestation")

    def test_extra_tracked_source_changes_block_verification(self):
        """The patch still reverses cleanly when unrelated files were also modified."""
        (self.binary.parent.parent / ".git").mkdir()
        status = " M tools/server/x.cpp\n M ggml/src/ggml.c\n?? scratch.txt"
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(runner=self.git_runner(status=status))
        self.assertFalse(record["verified"])
        self.assertEqual(record["foreign_source_changes"], [" M ggml/src/ggml.c"])
        self.assertIn("beyond the approved timing patch", record["reasons"][0])

    def test_the_patched_files_themselves_are_not_foreign_changes(self):
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = self.describe(runner=self.git_runner(status=" M tools/server/x.cpp\n?? notes.md"))
        self.assertTrue(record["verified"], record["reasons"])
        self.assertNotIn("foreign_source_changes", record)

    def test_a_runtime_without_the_timing_patch_is_not_verified(self):
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)):
            record = self.describe(runner=self.git_runner())
        self.assertFalse(record["verified"])
        self.assertIn("timing patch is not applied", record["reasons"][0])

    def test_an_unrelated_binary_never_borrows_a_commit_from_another_checkout(self):
        record = self.describe(runner=self.git_runner())
        self.assertFalse(record["verified"])
        self.assertEqual(record["commit"], ri.NOT_ESTABLISHED)
        self.assertEqual(record["source"], ri.NOT_ESTABLISHED)
        self.assertIn("not inside a Git checkout", record["reasons"][0])

    def test_a_matching_build_record_supplies_the_commit_and_patches(self):
        evidence = self.repo / "third_party/build_evidence/mac-cpu"
        evidence.mkdir(parents=True)
        (evidence / "build.json").write_text(json.dumps({
            "llama_cpp_commit": self.commit, "backend": "cpu",
            "patches": [{"patch": self.patch_file.name, "sha256": self.patch_sha, "state": "applied"}],
            "executables": [{"path": str(self.binary), "sha256": self.binary_sha}]}))
        record = self.describe(runner=self.git_runner())
        self.assertTrue(record["verified"], record["reasons"])
        self.assertEqual(record["source"], "build_record")
        self.assertEqual(record["build_backend"], "cpu")
        self.assertEqual(record["provenance_strength"], "build_record_matches_executable_sha256")

    def test_a_matching_build_record_is_preferred_over_the_surrounding_checkout(self):
        """The build record identifies this exact executable; the checkout only shows nearby source."""
        (self.binary.parent.parent / ".git").mkdir()
        evidence = self.repo / "third_party/build_evidence/mac-cpu"
        evidence.mkdir(parents=True)
        (evidence / "build.json").write_text(json.dumps({
            "llama_cpp_commit": self.commit, "backend": "cpu",
            "patches": [{"patch": self.patch_file.name, "sha256": self.patch_sha, "state": "applied"}],
            "executables": [{"path": str(self.binary), "sha256": self.binary_sha}]}))
        record = self.describe(runner=self.git_runner(commit="a" * 40))
        self.assertEqual(record["source"], "build_record")
        self.assertEqual(record["commit"], self.commit)
        self.assertTrue(record["verified"], record["reasons"])

    def test_a_build_record_for_a_different_binary_is_not_used(self):
        evidence = self.repo / "third_party/build_evidence/mac-cpu"
        evidence.mkdir(parents=True)
        (evidence / "build.json").write_text(json.dumps({
            "llama_cpp_commit": self.commit,
            "patches": [{"patch": self.patch_file.name, "sha256": self.patch_sha, "state": "applied"}],
            "executables": [{"path": "other", "sha256": "f" * 64}]}))
        record = self.describe(runner=self.git_runner())
        self.assertFalse(record["verified"])
        self.assertEqual(record["commit"], ri.NOT_ESTABLISHED)

    def test_a_missing_binary_is_reported_without_probing(self):
        self.binary.unlink()
        record = self.describe(runner=self.git_runner())
        self.assertFalse(record["verified"])
        self.assertIn("no executable at", record["reasons"][0])

    def test_backend_availability_is_recorded_when_probing(self):
        (self.binary.parent.parent / ".git").mkdir()
        with patch.object(ri.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            record = ri.describe_runtime(self.repo, self.binary, backend="metal",
                                         runner=lambda args, timeout=None: (
                                             METAL_DEVICES if "--list-devices" in [str(a) for a in args]
                                             else self.commit))
        self.assertTrue(record["backend_available"])
        self.assertEqual(record["devices"], ["MTL0", "BLAS"])


class TestStatusParsing(unittest.TestCase):
    """`git status --porcelain` encodes state in two leading columns; the path must survive intact."""

    def test_a_work_tree_modification_keeps_its_full_path(self):
        self.assertEqual(ri.status_entries(" M tools/server/server-common.cpp"),
                         [(" M", "tools/server/server-common.cpp")])

    def test_a_left_trimmed_line_is_still_parsed_correctly(self):
        # Defensive: an upstream caller that strips must not cause a one-character path shift.
        self.assertEqual(ri.status_entries("M tools/server/server-common.cpp"),
                         [("M", "tools/server/server-common.cpp")])

    def test_staged_untracked_ignored_and_renamed_shapes(self):
        text = ("A  added.c\n"
                "MM both.c\n"
                "?? scratch.txt\n"
                "!! ignored.o\n"
                "R  old/name.c -> new/name.c")
        self.assertEqual(ri.status_entries(text),
                         [("A ", "added.c"), ("MM", "both.c"), ("??", "scratch.txt"),
                          ("!!", "ignored.o"), ("R ", "new/name.c")])

    def test_quoted_paths_and_blank_lines(self):
        self.assertEqual(ri.status_entries(' M "tools/with space.cpp"\n\n'),
                         [(" M", "tools/with space.cpp")])

    def test_an_unparsable_line_is_kept_not_dropped(self):
        self.assertEqual(ri.status_entries("@@ nonsense"), [("@@", "nonsense")])


class TestRealCheckout(unittest.TestCase):
    """End to end against a real Git checkout and the real runner, not a stub.

    The defect this covers was invisible to stub runners: the production runner stripped the leading
    porcelain column, so the approved patch's own file - the first status entry on the real Mac runtime -
    was reported as a foreign source change and the runtime was falsely unverified.
    """

    @staticmethod
    def git(repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout

    # A file long enough that an edit far from the patch hunk keeps its surrounding context intact,
    # which is exactly when a reverse-apply check still succeeds.
    BASE_LINES = [f"source line {index}" for index in range(1, 41)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 real checkout ")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.checkout = root / "llama.cpp-under-test"
        self.repo = root / "repo"
        (self.repo / "manifests").mkdir(parents=True)
        (self.repo / "patches/llama.cpp").mkdir(parents=True)
        self.patched_file = "tools/server/server-common.cpp"
        self.foreign_file = "vendor/unrelated.c"  # sorts after the patched path in porcelain output
        for relative, lines in ((self.patched_file, self.BASE_LINES),
                                (self.foreign_file, ["vendor line 1"])):
            path = self.checkout / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n")
        self.git(self.checkout, "init", "-q", "-b", "main")
        self.git(self.checkout, "config", "user.email", "test@example.invalid")
        self.git(self.checkout, "config", "user.name", "EdgeLog test")
        self.git(self.checkout, "add", ".")
        self.git(self.checkout, "commit", "-q", "-m", "pinned revision")
        self.commit = self.git(self.checkout, "rev-parse", "HEAD").strip()
        # Apply "the approved patch" in the working tree, then capture it exactly as our patches/ do.
        self.patched_lines = list(self.BASE_LINES)
        self.patched_lines[35] = "A2 stage timing line"
        self.write_patched_file(self.patched_lines)
        self.patch_file = self.repo / "patches/llama.cpp/0001-mtmd-stage-timing.patch"
        self.patch_file.write_text(self.git(self.checkout, "diff"))
        (self.repo / "manifests/models.json").write_text(json.dumps({"llama_cpp_commit": self.commit}))
        self.binary = self.checkout / "build/bin/llama-server"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"not a real executable")  # no model, no build, never run

    def write_patched_file(self, lines):
        (self.checkout / self.patched_file).write_text("\n".join(lines) + "\n")

    def add_edit_inside_the_patched_file(self):
        """An unrelated edit in the already-patched file, far from the patch hunk's context."""
        sneaky = list(self.patched_lines)
        sneaky[2] = "unapproved extra change"
        self.write_patched_file(sneaky)

    def checkout_fingerprint(self):
        """Index bytes and tracked contents, to prove the caller's checkout is never mutated."""
        index = (self.checkout / ".git/index").read_bytes()
        listing = self.git(self.checkout, "ls-files", "-s")
        files = {path: (self.checkout / path).read_bytes()
                 for path in (self.patched_file, self.foreign_file)}
        return index, listing, files, self.git(self.checkout, "status", "--porcelain")

    def status(self):
        return ri.run_tool(["git", "-C", str(self.checkout), "status", "--porcelain"])

    def test_the_real_runner_preserves_the_leading_porcelain_column(self):
        first = self.status().splitlines()[0]
        self.assertTrue(first.startswith(" M "), repr(first))
        self.assertEqual(ri.status_entries(first), [(" M", self.patched_file)])

    def test_the_approved_patch_as_first_entry_is_not_a_foreign_change(self):
        record = ri.checkout_identity(self.binary.parent, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(record["commit"], self.commit)
        self.assertEqual([p["applied"] for p in record["patches"]], [True])
        self.assertEqual(record["foreign_changes"], [])
        self.assertIn(self.patched_file, record["local_changes"])

    def test_a_genuinely_foreign_tracked_edit_is_still_rejected(self):
        (self.checkout / self.foreign_file).write_text("int vendor() { return 99; }\n")
        tracked = [path for state, path in ri.status_entries(self.status()) if "?" not in state]
        # The approved patch's file is the first tracked entry, exactly as on the real Mac runtime.
        self.assertEqual(tracked, [self.patched_file, self.foreign_file])
        record = ri.checkout_identity(self.binary.parent, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(record["foreign_changes"], [f" M {self.foreign_file}"])
        self.assertEqual([p["applied"] for p in record["patches"]], [True])

    def test_untracked_files_are_not_foreign_changes(self):
        (self.checkout / "scratch.txt").write_text("local note\n")
        record = ri.checkout_identity(self.binary.parent, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(record["foreign_changes"], [])

    def test_describe_runtime_verifies_the_real_patched_checkout(self):
        record = ri.describe_runtime(self.repo, self.binary, backend="cpu", probe=False)
        self.assertTrue(record["verified"], record["reasons"])
        self.assertEqual(record["source"], "git_checkout")
        self.assertEqual(record["provenance_strength"],
                         "source_checkout_inferred_not_binary_attestation")
        self.assertNotIn("foreign_source_changes", record)

    def test_describe_runtime_rejects_the_real_checkout_with_extra_changes(self):
        (self.checkout / self.foreign_file).write_text("int vendor() { return 99; }\n")
        record = ri.describe_runtime(self.repo, self.binary, backend="cpu", probe=False)
        self.assertFalse(record["verified"])
        self.assertEqual(record["foreign_source_changes"], [f" M {self.foreign_file}"])
        self.assertIn("beyond the approved timing patch", record["reasons"][0])

    def test_an_edit_inside_an_already_patched_file_is_rejected(self):
        """The reverse-apply check still passes here: only the file contents reveal the extra change."""
        self.add_edit_inside_the_patched_file()
        pinned = ri.pinned_runtime(self.repo)
        record = ri.checkout_identity(self.binary.parent, pinned["patches"])
        self.assertEqual([p["applied"] for p in record["patches"]], [True])  # the patch is still there
        self.assertEqual(record["foreign_changes"], [])                      # the path is still allowed
        self.assertEqual(len(record["source_content_problems"]), 1)
        self.assertIn(self.patched_file, record["source_content_problems"][0])
        described = ri.describe_runtime(self.repo, self.binary, backend="cpu", probe=False)
        self.assertFalse(described["verified"])
        self.assertEqual(described["source_content_problems"], record["source_content_problems"])
        self.assertIn("not HEAD plus exactly the approved", described["reasons"][0])

    def test_exactly_the_approved_patch_has_no_content_problem(self):
        record = ri.checkout_identity(self.binary.parent, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(record["source_content_problems"], [])
        self.assertEqual(ri.patched_source_problems(self.checkout,
                                                    ri.pinned_runtime(self.repo)["patches"]), [])

    def test_a_deleted_patched_file_is_reported(self):
        (self.checkout / self.patched_file).unlink()
        problems = ri.patched_source_problems(self.checkout, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(len(problems), 1)
        self.assertIn("missing from the runtime source tree", problems[0])

    def test_a_tree_the_patch_no_longer_applies_to_is_reported_not_assumed_clean(self):
        self.git(self.checkout, "checkout", "--", self.patched_file)  # revert to HEAD, patch absent
        self.git(self.checkout, "commit", "-q", "-am", "unrelated upstream change", "--allow-empty")
        self.write_patched_file(["completely different content"])
        self.git(self.checkout, "commit", "-q", "-am", "rewrite the patched file")
        problems = ri.patched_source_problems(self.checkout, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(len(problems), 1)
        self.assertIn("could not reconstruct the expected sources", problems[0])

    def test_the_content_check_never_mutates_the_callers_checkout(self):
        before = self.checkout_fingerprint()
        ri.checkout_identity(self.binary.parent, ri.pinned_runtime(self.repo)["patches"])
        ri.describe_runtime(self.repo, self.binary, backend="cpu", probe=False)
        self.add_edit_inside_the_patched_file()
        dirty = self.checkout_fingerprint()
        ri.checkout_identity(self.binary.parent, ri.pinned_runtime(self.repo)["patches"])
        self.assertEqual(self.checkout_fingerprint(), dirty)  # even the rejected tree is left as it was
        self.write_patched_file(self.patched_lines)
        self.assertEqual(self.checkout_fingerprint(), before)

    def test_the_expectation_is_built_outside_the_checkout(self):
        pinned = ri.pinned_runtime(self.repo)
        workspaces = []
        real = ri.tempfile.TemporaryDirectory

        def record_workspace(*args, **kwargs):
            handle = real(*args, **kwargs)
            workspaces.append(Path(handle.name))
            return handle
        with patch.object(ri.tempfile, "TemporaryDirectory", side_effect=record_workspace):
            sources, problem = ri.expected_patched_sources(self.checkout, pinned["patches"])
        self.assertIsNone(problem)
        self.assertEqual(sorted(sources), [self.patched_file])
        self.assertEqual(sources[self.patched_file].decode().splitlines(), self.patched_lines)
        self.assertEqual(len(workspaces), 1)
        self.assertFalse(str(workspaces[0]).startswith(str(self.checkout)))
        self.assertFalse(workspaces[0].exists())  # cleaned up, so concurrent runs cannot collide

    def test_a_relative_repository_path_still_finds_the_patches(self):
        """The CI step calls describe_runtime('.', ...): patch paths must resolve from the checkout."""
        original = Path.cwd()
        os.chdir(self.repo)
        self.addCleanup(os.chdir, original)
        pinned = ri.pinned_runtime(".")
        self.assertTrue(Path(pinned["patches"][0]["path"]).is_absolute())
        record = ri.describe_runtime(".", self.binary, backend="cpu", probe=False)
        self.assertTrue(record["verified"], record["reasons"])


class TestCommitComparison(unittest.TestCase):
    def test_version_commit_is_parsed_from_the_real_output_shape(self):
        self.assertEqual(ri.version_commit("version: 0.7.0-dev (build 1, commit 620d222)"), "620d222")
        self.assertIsNone(ri.version_commit("usage: llama-server [options]"))
        self.assertIsNone(ri.version_commit(""))

    def test_short_and_long_forms_are_the_same_commit(self):
        pinned = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
        self.assertTrue(ri.commits_agree("620d222", pinned))
        self.assertTrue(ri.commits_agree(pinned, pinned))
        self.assertFalse(ri.commits_agree("620d223", pinned))
        self.assertFalse(ri.commits_agree(None, pinned))
        self.assertFalse(ri.commits_agree(ri.NOT_ESTABLISHED, pinned))


class TestPinnedRuntime(unittest.TestCase):
    def test_the_repository_pins_the_commit_and_the_timing_patch(self):
        pinned = ri.pinned_runtime(REPO)
        self.assertEqual(pinned["commit"], "620d2225cc436ab0b001e3200e590e3b286ef9ab")
        self.assertEqual([p["patch"] for p in pinned["patches"]], ["0001-mtmd-stage-timing.patch"])
        self.assertEqual(pinned["patches"][0]["sha256"],
                         "b9205fee511869a5a78cd674d48cf3cd430d000d6b520d89a5d130571d6a0807")


if __name__ == "__main__":
    unittest.main()
