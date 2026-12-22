"""run.py guards: wrong model bytes, unsupported capture and GPU offload never reach a "completed" run.

These exercise the entry point itself, because the bug being prevented is a run that starts the server
(or reports success) when the inputs or the runtime were not what the manifest says.
"""
import argparse
import hashlib
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import platform_runtime as pr  # noqa: E402
import run  # noqa: E402
import runtime as runtime_module  # noqa: E402


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class TestOffloadFlags(unittest.TestCase):
    """A CPU run must stay on the CPU - language layers *and* vision projector - even if the selected
    binary contains Metal or CUDA. `--n-gpu-layers 0` alone leaves the mmproj offloaded."""

    CONFIG_RUNTIME = {"sampling": run.B0_SAMPLING, "threads": 4, "context_size": 8192, "parallel_slots": 1}

    def test_cpu_disables_both_language_and_vision_offload_in_both_entry_points(self):
        self.assertEqual(pr.offload_flags(pr.CPU), ["--n-gpu-layers", "0", "--no-mmproj-offload"])
        smoke = run.server_command("llama-server", "d.gguf", "m.gguf", 8080, 4, 8192,
                                   pr.offload_flags(pr.CPU))
        baseline = runtime_module.server_command("llama-server", "d.gguf", "m.gguf", 8080,
                                                 self.CONFIG_RUNTIME, pr.offload_flags(pr.CPU))
        for cmd in (smoke, baseline):
            self.assertEqual(cmd[cmd.index("--n-gpu-layers") + 1], "0")
            self.assertIn("--no-mmproj-offload", cmd)
            self.assertNotIn("--mmproj-offload", cmd)

    def test_gpu_backends_offload_both_and_inherited_commands_stay_unchanged(self):
        for backend in (pr.METAL, pr.CUDA):
            with self.subTest(backend=backend):
                self.assertEqual(pr.offload_flags(backend),
                                 ["--n-gpu-layers", "999", "--mmproj-offload"])
        self.assertEqual(pr.offload_flags(pr.INHERITED), [])
        inherited = runtime_module.server_command("llama-server.exe", "d.gguf", "m.gguf", 8081,
                                                  self.CONFIG_RUNTIME, pr.offload_flags(pr.INHERITED))
        for flag in ("--n-gpu-layers", "--mmproj-offload", "--no-mmproj-offload"):
            self.assertNotIn(flag, inherited)

    def test_the_resolved_profile_carries_the_flags_the_command_uses(self):
        profile = pr.resolve(REPO, system="Darwin", vcgencmd=False, backend="metal",
                             thread_probe=lambda: 4)
        self.assertEqual(profile.offload, ["--n-gpu-layers", "999", "--mmproj-offload"])
        self.assertEqual(profile.describe()["offload_flags"], profile.offload)

    def test_the_windows_default_is_not_labelled_cpu(self):
        profile = pr.resolve(REPO, system="Windows", machine="AMD64", vcgencmd=False)
        self.assertEqual(profile.backend, pr.INHERITED)
        self.assertIsNone(profile.gpu_layers)
        self.assertEqual(profile.offload, [])
        self.assertIn("not asserted here", profile.describe()["acceleration_claim"])

    def test_the_pi_profile_keeps_cpu_only_with_both_offloads_disabled(self):
        profile = pr.resolve(REPO, platform_override="pi", vcgencmd=True)
        self.assertEqual(profile.backend, pr.CPU)
        self.assertEqual(profile.gpu_layers, 0)
        self.assertIn("--no-mmproj-offload", profile.offload)
        for backend in (pr.METAL, pr.CUDA):
            with self.assertRaises(pr.PlatformError):
                pr.resolve(REPO, platform_override="pi", vcgencmd=True, backend=backend)

    def test_the_explicit_offload_flags_are_still_a_valid_b0_launch(self):
        import config
        cmd = runtime_module.server_command("llama-server", "d.gguf", "m.gguf", 8080, self.CONFIG_RUNTIME,
                                            pr.offload_flags(pr.CPU))
        self.assertEqual(config.validate_launch(cmd), [])


class TestCameraGuard(unittest.TestCase):
    def test_mac_and_windows_capture_is_refused_with_the_real_reason(self):
        for platform_id in (pr.MAC, pr.PC):
            with self.subTest(platform=platform_id):
                problems = pr.camera_problems(platform_id, "/dev/video0")
                self.assertEqual(len(problems), 1)
                self.assertIn("V4L2", problems[0])
                self.assertIn("--stream", problems[0])

    def test_a_missing_pi_device_is_refused_before_anything_loads(self):
        problems = pr.camera_problems(pr.PI, "/dev/video9", exists=lambda path: False,
                                      tools=lambda tool: "/usr/bin/" + tool)
        self.assertEqual(len(problems), 1)
        self.assertIn("/dev/video9 does not exist", problems[0])

    def test_missing_capture_tools_are_named(self):
        problems = pr.camera_problems(pr.LINUX, "/dev/video0", exists=lambda path: True,
                                      tools=lambda tool: None if tool == "ffmpeg" else "/usr/bin/v4l2-ctl")
        self.assertEqual(len(problems), 1)
        self.assertIn("ffmpeg is not installed", problems[0])

    def test_a_present_device_with_tools_is_allowed(self):
        self.assertEqual(pr.camera_problems(pr.PI, "/dev/video0", exists=lambda path: True,
                                            tools=lambda tool: "/usr/bin/" + tool), [])

    def test_a_zero_frame_capture_is_a_failure_not_a_completed_run(self):
        self.assertTrue(pr.capture_failed(0))
        self.assertFalse(pr.capture_failed(1))


class TestSchedulerEvidenceFields(unittest.TestCase):
    def test_fields_are_copied_when_the_scheduler_reports_them(self):
        manifest = {"run_completion_status": "completed", "termination_reason": None}
        run.scheduler_evidence(manifest, {"evidence_failures": [], "unposted_jobs": ["job-7"],
                                          "abandoned_in_flight": 1})
        self.assertEqual(manifest["unposted_jobs"], ["job-7"])
        self.assertEqual(manifest["abandoned_in_flight"], 1)
        self.assertEqual(manifest["run_completion_status"], "completed")

    def test_an_evidence_failure_cannot_stay_completed(self):
        manifest = {"run_completion_status": "completed", "termination_reason": None}
        run.scheduler_evidence(manifest, {"evidence_failures": [{"job": "job-3", "stage": "response"}]})
        self.assertEqual(manifest["run_completion_status"], "terminated")
        self.assertIn("required evidence could not be saved", manifest["termination_reason"])

    def test_a_scheduler_without_these_fields_says_so_instead_of_claiming_zero(self):
        manifest = {"run_completion_status": "completed", "termination_reason": None}
        run.scheduler_evidence(manifest, {"accounting": {}})
        for field in run.SCHEDULER_EVIDENCE_FIELDS:
            self.assertEqual(manifest[field], run.NOT_REPORTED)
        self.assertEqual(manifest["run_completion_status"], "completed")


class TestBaselineModelGuard(unittest.TestCase):
    """The decisive check: wrong model bytes must block before llama-server is ever started."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 run guard ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / "gguf"
        self.models.mkdir()
        spec = json.loads((REPO / "manifests/models.json").read_text())
        self.artifacts = {a["file"]: a for a in spec["artifacts"]}
        # Correct names, correct sizes are impossible to fake here; use wrong bytes of a wrong size and a
        # same-name file, which is exactly what a different conversion looks like to the file system.
        for name in self.artifacts:
            (self.models / name).write_bytes(b"not the frozen conversion")
        self.server_bin = self.root / "fake build" / "bin" / "llama-server"
        self.server_bin.parent.mkdir(parents=True)
        self.server_bin.write_bytes(b"fake binary")
        self.stream = self.root / "stream.json"
        self.stream.write_text(json.dumps({"stream_id": "guard_test", "fps": 30, "width": 800,
                                           "height": 600, "frames": []}))
        # Own results root: this fixture never reads or deletes anything in the shared results/ folder.
        self.results = self.root / "results"
        self.results.mkdir()
        results_patcher = patch.object(run, "RESULTS", self.results)
        results_patcher.start()
        self.addCleanup(results_patcher.stop)

    def new_run_dir(self):
        created = sorted(path for path in self.results.iterdir() if path.is_dir())
        self.assertEqual(len(created), 1, created)
        return created[0]

    def args(self, **overrides):
        base = dict(config=str(REPO / "configs/b0_teacher.yaml"), stream=str(self.stream), camera=False,
                    duration=None, device="/dev/video0", consent_confirmed=False, speed=1.0,
                    platform=None, backend=None, server_bin=self.server_bin, model_dir=self.models,
                    port=free_port(), threads=None, wall_limit=None, ready_timeout=5, mock_vlm=None,
                    note="model guard regression")
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_wrong_model_bytes_block_the_run_before_the_server_starts(self):
        with patch.object(runtime_module, "Runtime") as server:
            code = run.cmd_baseline(self.args())
        self.assertEqual(code, 1)
        server.assert_not_called()  # llama-server was never started
        run_dir = self.new_run_dir()
        self.assertFalse((run_dir / "server.log").exists())
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        self.assertEqual(manifest["run_completion_status"], "blocked_preflight")
        self.assertIn("model preflight failed", manifest["termination_reason"])
        self.assertFalse(manifest["model_preflight"]["ok"])
        self.assertNotEqual(manifest["evidence_scope"], "pi_device_evidence")
        self.assertNotIn("job_frame_accounting", manifest)

    def test_a_same_name_same_size_different_conversion_also_blocks(self):
        """The real risk: correct filenames and byte count, different weights (native conversion)."""
        fake_spec = {role: {"file": name, "bytes": (self.models / name).stat().st_size,
                            "sha256": hashlib.sha256(b"the frozen conversion").hexdigest()}
                     for role, name in (("language", "qwen3.5-2b-bf16.gguf"),
                                        ("vision", "mmproj-qwen3.5-2b-f16.gguf"))}
        with patch.object(run.model_guard, "baseline_artifacts", return_value=fake_spec), \
             patch.object(runtime_module, "Runtime") as server:
            code = run.cmd_baseline(self.args())
        self.assertEqual(code, 1)
        server.assert_not_called()
        manifest = json.loads((self.new_run_dir() / "run_manifest.json").read_text())
        self.assertEqual(manifest["run_completion_status"], "blocked_preflight")
        problems = manifest["model_preflight"]["problems"]
        self.assertTrue(all("SHA-256" in problem for problem in problems), problems)
        decoder = manifest["model_preflight"]["artifacts"][0]
        self.assertEqual(decoder["bytes"], decoder["expected_bytes"])  # size matched, bytes did not
        self.assertFalse(decoder["matches"])

    def test_an_unverified_override_binary_does_not_borrow_a_commit(self):
        with patch.object(runtime_module, "Runtime"):
            run.cmd_baseline(self.args())
        manifest = json.loads((self.new_run_dir() / "run_manifest.json").read_text())
        self.assertEqual(manifest["llama_cpp_commit"], "unknown_unverified")
        self.assertFalse(manifest["runtime_provenance"]["verified"])
        self.assertEqual(manifest["evidence_scope"], "unverified_runtime_diagnostic")

    def test_the_mock_path_never_hashes_model_files(self):
        with patch.object(run.model_guard, "sha256_file",
                          side_effect=AssertionError("the mock path must not hash model files")):
            code = run.cmd_baseline(self.args(mock_vlm=0.0, stream=str(self.stream)))
        manifest = json.loads((self.new_run_dir() / "run_manifest.json").read_text())
        self.assertEqual(manifest["evidence_scope"], "diagnostic_mock_vlm")
        self.assertNotIn("model_preflight", manifest)
        self.assertEqual(manifest["llama_cpp_commit"], "mock_vlm (no runtime launched)")
        self.assertEqual(manifest["runtime_provenance"], "mock_vlm (no runtime launched)")
        self.assertIn(code, (0, 1))  # an empty stream completes or drains; the point is that it ran


if __name__ == "__main__":
    unittest.main()
