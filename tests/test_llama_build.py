"""Build helper checks: refuse impossible builds, keep the pinned commit and never reset another checkout.

No compiler runs here: cmake/git calls are captured so the plan, the refusals and the evidence record are
tested without a 20-minute build.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import build_llama as bl  # noqa: E402
import platform_runtime as pr  # noqa: E402


def args(**overrides):
    base = dict(platform=pr.MAC, backend=pr.CPU, commit=None, checkout=None,
                evidence_dir=Path("/tmp/a2-build-evidence"), jobs=3, targets=["llama-server"],
                no_patches=False, dry_run=False)
    base.update(overrides)
    return type("Args", (), base)()


class TestPins(unittest.TestCase):
    def test_commit_comes_from_the_manifest_and_matches_the_pi_build_evidence(self):
        recorded = (REPO / "manifests/build/llama_cpp_commit.txt").read_text().strip()
        self.assertEqual(bl.pinned_commit(), recorded)

    def test_a_manifest_without_a_valid_commit_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "manifests").mkdir()
            (Path(tmp) / "manifests/models.json").write_text(json.dumps({"llama_cpp_commit": "main"}))
            with self.assertRaisesRegex(bl.BuildError, "no valid llama_cpp_commit"):
                bl.pinned_commit(repo=tmp)

    def test_the_approved_timing_patch_is_found_and_its_paths_are_known(self):
        patches = bl.patch_files()
        self.assertEqual([p.name for p in patches], ["0001-mtmd-stage-timing.patch"])
        self.assertEqual(bl.patched_paths(patches),
                         {"tools/server/server-common.cpp", "tools/server/server-common.h",
                          "tools/server/server-context.cpp"})


class TestPlan(unittest.TestCase):
    def test_cpu_plan_disables_every_accelerator_and_names_its_own_checkout(self):
        record = bl.plan(args(), "a" * 40, bl.patch_files())
        self.assertIn("-DGGML_METAL=OFF", record["cmake_configure"])
        self.assertIn("-DGGML_CUDA=OFF", record["cmake_configure"])
        self.assertIn("llama.cpp-mac-cpu", record["checkout"])
        self.assertNotIn(str(REPO / "third_party/llama.cpp") + "/", record["checkout"] + "/")
        self.assertEqual(record["acceleration_claim"],
                         "llama.cpp CPU backend with --n-gpu-layers 0 --no-mmproj-offload (language and "
                         "vision); no GPU/NPU acceleration claimed")
        self.assertEqual(record["evidence_scope"], "host_diagnostic_not_pi_evidence")
        self.assertEqual(record["patches"][0]["sha256"], bl.sha256(bl.patch_files()[0]))

    def test_metal_plan_turns_on_exactly_one_accelerator(self):
        record = bl.plan(args(backend=pr.METAL), "a" * 40, [])
        self.assertIn("-DGGML_METAL=ON", record["cmake_configure"])
        self.assertIn("-DGGML_METAL_EMBED_LIBRARY=ON", record["cmake_configure"])
        self.assertIn("-DGGML_CUDA=OFF", record["cmake_configure"])

    def test_dry_run_touches_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "llama build"
            with patch.object(bl, "command") as command, patch.object(bl, "preflight") as preflight:
                code = bl.run_build(args(dry_run=True, checkout=checkout,
                                         evidence_dir=Path(tmp) / "evidence"))
            self.assertEqual(code, 0)
            command.assert_not_called()
            preflight.assert_not_called()
            self.assertFalse(checkout.exists())
            self.assertFalse((Path(tmp) / "evidence").exists())


class TestRefusals(unittest.TestCase):
    def test_the_pi_and_windows_runtimes_keep_their_own_scripts(self):
        with self.assertRaisesRegex(bl.BuildError, "setup_pi.sh"):
            bl.refuse_foreign_platform(pr.PI)
        with self.assertRaisesRegex(bl.BuildError, "macOS and Linux"):
            bl.refuse_foreign_platform(pr.PC)

    def test_cross_os_builds_are_refused(self):
        with self.assertRaisesRegex(bl.BuildError, "Cannot build a linux executable on a mac host"):
            bl.preflight(pr.LINUX, pr.CPU, detected=pr.MAC)

    def test_old_cmake_is_reported_with_the_required_version(self):
        with self.assertRaisesRegex(bl.BuildError, "older than the required"):
            bl.preflight(pr.MAC, pr.CPU, detected=pr.MAC,
                         run=lambda *a, **k: "cmake version 3.10.2")

    def test_cuda_without_nvcc_is_refused(self):
        with patch.object(bl.shutil, "which", side_effect=lambda tool: None if tool == "nvcc" else "/usr/bin"):
            with self.assertRaisesRegex(bl.BuildError, "needs the CUDA toolkit"):
                bl.preflight(pr.LINUX, pr.CUDA, detected=pr.LINUX,
                             run=lambda *a, **k: "cmake version 3.31.6")

    def test_metal_without_the_offline_compiler_still_builds_with_embedded_shaders(self):
        with patch.object(bl, "metal_compiler", return_value=""), \
             patch.object(bl.shutil, "which", return_value="/usr/bin/tool"), \
             patch("builtins.print") as printed:
            bl.preflight(pr.MAC, pr.METAL, detected=pr.MAC, run=lambda *a, **k: "cmake version 3.26.1")
        self.assertIn("GGML_METAL_EMBED_LIBRARY", " ".join(str(call) for call in printed.call_args_list))

    def test_xcrun_error_output_is_not_mistaken_for_a_metal_compiler(self):
        self.assertEqual(bl.metal_compiler(
            run=lambda *a, **k: 'xcrun: error: unable to find utility "metal"'), "")
        self.assertEqual(bl.metal_compiler(run=lambda *a, **k: "metal version 32023.610\nTarget: air64"),
                         "metal version 32023.610")


class TestCheckoutSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 build with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.checkout = Path(self.tmp.name) / "llama.cpp-mac-cpu"
        (self.checkout / ".git").mkdir(parents=True)
        self.commit = "c" * 40
        self.calls = []

    def fake_git(self, status):
        def run(args, **kwargs):
            args = [str(a) for a in args]
            self.calls.append(args)
            if args[-1] == "origin":
                return bl.LLAMA_URL
            if args[-1] == "HEAD":
                return self.commit
            if "status" in args:
                return status
            return ""
        return run

    def ensure(self, status):
        """Path-level gate with stubbed git calls.

        This fixture has no real Git objects, so the source-content comparison is stubbed here; it has
        its own end-to-end coverage against a real repository in TestRealCheckoutGate.
        """
        with patch.object(bl.ri, "patched_source_problems", return_value=[]):
            return bl.ensure_checkout(self.checkout, self.commit, bl.patch_files(),
                                      run=self.fake_git(status))

    def test_an_applied_patch_is_not_mistaken_for_foreign_work(self):
        status = "\n".join(f" M {path}" for path in sorted(bl.patched_paths(bl.patch_files())))
        self.assertFalse(self.ensure(status))
        self.assertFalse(any("checkout" in call or "reset" in call for call in self.calls))

    def test_a_left_trimmed_first_status_line_is_still_the_applied_patch(self):
        """The real runner used to strip the leading porcelain column, shifting the first path."""
        paths = sorted(bl.patched_paths(bl.patch_files()))
        trimmed = "\n".join([f"M {paths[0]}"] + [f" M {path}" for path in paths[1:]])
        self.assertFalse(self.ensure(trimmed))

    def test_untracked_files_do_not_block_a_rebuild(self):
        self.assertFalse(self.ensure(" M tools/server/server-common.cpp\n?? build/\n!! ignored.o"))

    def test_another_developers_changes_stop_the_build(self):
        with self.assertRaisesRegex(bl.BuildError, "not from patches/llama.cpp"):
            bl.ensure_checkout(self.checkout, self.commit, bl.patch_files(),
                               run=self.fake_git(" M ggml/src/ggml.c"))
        self.assertFalse(any("checkout" in call or "reset" in call for call in self.calls))

    def test_a_checkout_at_another_revision_is_never_moved(self):
        def run(args, **kwargs):
            args = [str(a) for a in args]
            self.calls.append(args)
            return bl.LLAMA_URL if args[-1] == "origin" else "d" * 40
        with self.assertRaisesRegex(bl.BuildError, "does not check out over existing work"):
            bl.ensure_checkout(self.checkout, self.commit, [], run=run)
        self.assertFalse(any("checkout" in call or "reset" in call for call in self.calls))

    def test_a_foreign_remote_is_refused(self):
        with self.assertRaisesRegex(bl.BuildError, "Unexpected llama.cpp remote"):
            bl.ensure_checkout(self.checkout, self.commit, [],
                               run=lambda args, **kw: "https://example.invalid/fork.git")

    def test_a_non_git_directory_is_refused(self):
        plain = Path(self.tmp.name) / "plain dir"
        plain.mkdir()
        with self.assertRaisesRegex(bl.BuildError, "exists without Git"):
            bl.ensure_checkout(plain, self.commit, [], run=self.fake_git(""))

    def test_a_missing_checkout_is_fetched_at_the_pinned_commit(self):
        fresh = Path(self.tmp.name) / "new checkout"
        calls = []

        def run(args, **kwargs):
            args = [str(a) for a in args]
            calls.append(args)
            return self.commit if args[-1] == "HEAD" else ""
        self.assertTrue(bl.ensure_checkout(fresh, self.commit, [], run=run))
        fetched = [call for call in calls if "fetch" in call]
        self.assertEqual(fetched[0][-5:], ["fetch", "--depth", "1", "origin", self.commit])
        self.assertIn(["git", "-C", str(fresh), "checkout", "--detach", self.commit], calls)

    def test_a_wrong_fetched_revision_is_refused(self):
        fresh = Path(self.tmp.name) / "wrong revision"
        with self.assertRaisesRegex(bl.BuildError, "does not match manifests/models.json"):
            bl.ensure_checkout(fresh, self.commit, [], run=lambda args, **kw: "e" * 40)


class TestRealCheckoutGate(unittest.TestCase):
    """The same check against a real Git repository and the real runner, not a stub."""

    @staticmethod
    def git(repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout

    BASE_LINES = [f"source line {index}" for index in range(1, 41)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 real build gate ")
        self.addCleanup(self.tmp.cleanup)
        self.checkout = Path(self.tmp.name) / "llama.cpp-under-test"
        self.patch_dir = Path(self.tmp.name) / "patches/llama.cpp"
        self.patch_dir.mkdir(parents=True)
        self.patched_file = "tools/server/server-common.cpp"
        self.foreign_file = "zz-vendor/unrelated.c"  # sorts after the patched path
        for relative, lines in ((self.patched_file, self.BASE_LINES),
                                (self.foreign_file, ["vendor line 1"])):
            path = self.checkout / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n")
        self.git(self.checkout, "init", "-q", "-b", "main")
        self.git(self.checkout, "config", "user.email", "test@example.invalid")
        self.git(self.checkout, "config", "user.name", "EdgeLog test")
        self.git(self.checkout, "remote", "add", "origin", bl.LLAMA_URL)
        self.git(self.checkout, "add", ".")
        self.git(self.checkout, "commit", "-q", "-m", "pinned revision")
        self.commit = self.git(self.checkout, "rev-parse", "HEAD").strip()
        # The approved patch, applied in the working tree and captured exactly as patches/ holds it.
        self.patched_lines = list(self.BASE_LINES)
        self.patched_lines[35] = "A2 stage timing line"
        self.write_patched_file(self.patched_lines)
        patch_file = self.patch_dir / "0001-mtmd-stage-timing.patch"
        patch_file.write_text(self.git(self.checkout, "diff"))
        self.patches = [{"patch": patch_file.name, "sha256": bl.sha256(patch_file), "path": patch_file}]

    def write_patched_file(self, lines):
        (self.checkout / self.patched_file).write_text("\n".join(lines) + "\n")

    def test_the_patched_file_as_first_entry_does_not_block_a_rebuild(self):
        first = bl.command(["git", "-C", self.checkout, "status", "--porcelain"],
                           capture=True, quiet=True).splitlines()[0]
        self.assertTrue(first.startswith(" M "), repr(first))
        self.assertFalse(bl.ensure_checkout(self.checkout, self.commit, self.patches))

    def test_a_genuinely_foreign_tracked_edit_still_blocks(self):
        (self.checkout / self.foreign_file).write_text("vendor line 1 edited\n")
        with self.assertRaises(bl.BuildError) as caught:
            bl.ensure_checkout(self.checkout, self.commit, self.patches)
        self.assertIn(self.foreign_file, str(caught.exception))
        self.assertNotIn(self.patched_file, str(caught.exception))

    def test_an_extra_edit_inside_the_patched_file_blocks_the_build(self):
        """Allowed path, patch still reversible, different build input: refuse it."""
        sneaky = list(self.patched_lines)
        sneaky[2] = "unapproved extra change"
        self.write_patched_file(sneaky)
        with self.assertRaises(bl.BuildError) as caught:
            bl.ensure_checkout(self.checkout, self.commit, self.patches)
        message = str(caught.exception)
        self.assertIn("not HEAD plus exactly the approved patch set", message)
        self.assertIn(self.patched_file, message)
        self.assertNotIn("Use --checkout with a new path.\nUse", message)  # one clear instruction

    def test_the_gate_leaves_the_checkout_and_index_untouched(self):
        def fingerprint():
            return ((self.checkout / ".git/index").read_bytes(),
                    self.git(self.checkout, "ls-files", "-s"),
                    (self.checkout / self.patched_file).read_bytes(),
                    self.git(self.checkout, "status", "--porcelain"))
        before = fingerprint()
        self.assertFalse(bl.ensure_checkout(self.checkout, self.commit, self.patches))
        self.assertEqual(fingerprint(), before)
        sneaky = list(self.patched_lines)
        sneaky[2] = "unapproved extra change"
        self.write_patched_file(sneaky)
        dirty = fingerprint()
        with self.assertRaises(bl.BuildError):
            bl.ensure_checkout(self.checkout, self.commit, self.patches)
        self.assertEqual(fingerprint(), dirty)  # a rejected checkout is reported, never repaired


class TestPatchApplication(unittest.TestCase):
    def test_an_already_applied_patch_is_detected_and_not_reapplied(self):
        with tempfile.TemporaryDirectory() as tmp:
            patch_file = Path(tmp) / "0001-x.patch"
            patch_file.write_text("diff --git a/tools/server/x.cpp b/tools/server/x.cpp\n")
            calls = []
            with patch.object(bl.subprocess, "run", return_value=type("R", (), {"returncode": 0})()):
                applied = bl.apply_patches(Path(tmp), [patch_file],
                                           run=lambda args, **kw: calls.append([str(a) for a in args]))
            self.assertEqual(applied[0]["state"], "already_applied")
            self.assertEqual(calls, [])

    def test_a_missing_patch_is_applied_once_with_its_hash_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            patch_file = Path(tmp) / "0001-x.patch"
            patch_file.write_text("diff --git a/tools/server/x.cpp b/tools/server/x.cpp\n")
            calls = []
            with patch.object(bl.subprocess, "run", return_value=type("R", (), {"returncode": 1})()):
                applied = bl.apply_patches(Path(tmp), [patch_file],
                                           run=lambda args, **kw: calls.append([str(a) for a in args]))
            self.assertEqual(applied[0]["state"], "applied")
            self.assertEqual(applied[0]["sha256"], bl.sha256(patch_file))
            self.assertEqual(len(calls), 1)
            self.assertIn("apply", calls[0])


class TestEvidence(unittest.TestCase):
    def test_build_evidence_records_commit_patches_flags_and_executable_identity(self):
        with tempfile.TemporaryDirectory(prefix="a2 evidence ") as tmp:
            build_dir = Path(tmp) / "build"
            build_dir.mkdir()
            (build_dir / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
            binary = build_dir / "bin" / "llama-server"
            binary.parent.mkdir()
            binary.write_bytes(b"fake executable")
            record = bl.plan(args(evidence_dir=Path(tmp) / "evidence"), "f" * 40, bl.patch_files())
            record.update(toolchain={"cmake": "cmake version 3.26.1"}, local_changes=" M tools/server/x.cpp",
                          executables=[bl.executable_identity(binary)])
            out = bl.write_evidence(args(evidence_dir=Path(tmp) / "evidence"), record, build_dir)
            self.assertEqual((out / "llama_cpp_commit.txt").read_text().strip(), "f" * 40)
            self.assertIn("patches/llama.cpp/0001-mtmd-stage-timing.patch",
                          (out / "llama_cpp_patches_sha256.txt").read_text())
            self.assertIn("CMAKE_BUILD_TYPE", (out / "CMakeCache.txt").read_text())
            saved = json.loads((out / "build.json").read_text())
            self.assertEqual(saved["executables"][0]["sha256"], bl.sha256(binary))
            self.assertTrue(saved["executables"][0]["present"])
            self.assertIn("-DGGML_METAL=OFF", saved["cmake_configure"])

    def test_a_missing_executable_is_reported_as_absent(self):
        self.assertFalse(bl.executable_identity(Path("/nonexistent/llama-server"))["present"])

    def test_an_unrunnable_binary_still_gets_an_identity_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "llama-server"
            binary.write_bytes(b"not executable")
            identity = bl.executable_identity(binary)
            self.assertTrue(identity["present"])
            self.assertEqual(identity["sha256"], bl.sha256(binary))
            self.assertIn("unavailable", identity["version"])


if __name__ == "__main__":
    unittest.main()
