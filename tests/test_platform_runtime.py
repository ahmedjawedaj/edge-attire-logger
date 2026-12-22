"""Platform/backend/path selection: real failure modes, not a mirror of the lookup tables.

Covers a CPU host with no CUDA, paths containing spaces, missing executables/models, refused override
combinations, and the unchanged Pi and Windows defaults that existing evidence was produced with.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import platform_runtime as pr  # noqa: E402


class TestDetection(unittest.TestCase):
    def test_vcgencmd_decides_the_pi_whatever_the_os_reports(self):
        self.assertEqual(pr.detect_platform(system="Linux", machine="aarch64", vcgencmd=True), pr.PI)

    def test_each_supported_host_is_distinguished(self):
        self.assertEqual(pr.detect_platform(system="Darwin", machine="arm64", vcgencmd=False), pr.MAC)
        self.assertEqual(pr.detect_platform(system="Linux", machine="x86_64", vcgencmd=False), pr.LINUX)
        self.assertEqual(pr.detect_platform(system="Windows", machine="AMD64", vcgencmd=False), pr.PC)

    def test_unknown_system_is_not_assumed_to_be_windows(self):
        with self.assertRaisesRegex(pr.PlatformError, "Unsupported platform 'freebsd'"):
            pr.detect_platform(system="FreeBSD", machine="amd64", vcgencmd=False)

    def test_mac_threads_use_performance_cores_then_fall_back(self):
        with patch.object(pr.platform, "system", return_value="Darwin"):
            self.assertEqual(pr.host_thread_default(run=lambda args: "6\n"), 6)
            with patch.object(pr.os, "cpu_count", return_value=10):
                self.assertEqual(pr.host_thread_default(run=lambda args: "not a number"), 10)


class TestDefaults(unittest.TestCase):
    """The Pi and Windows profiles must stay byte-identical to the values run.py used before."""

    def resolve(self, **kwargs):
        kwargs.setdefault("vcgencmd", False)
        return pr.resolve(REPO, **kwargs)

    def test_pi_defaults_are_unchanged(self):
        profile = self.resolve(platform_override="pi", vcgencmd=True)
        self.assertEqual(profile.server_bin, REPO / "third_party/llama.cpp/build/bin/llama-server")
        self.assertEqual(profile.model_dir, Path.home() / "models")
        self.assertEqual((profile.threads, profile.port, profile.run_prefix), (4, 8080, "s0"))
        self.assertTrue(profile.telemetry)
        self.assertEqual(profile.evidence_scope, "pi_device_evidence")
        self.assertEqual(profile.backend, pr.CPU)
        self.assertEqual(profile.decoder.name, "qwen3.5-2b-bf16.gguf")

    def test_windows_defaults_are_unchanged(self):
        profile = self.resolve(system="Windows", machine="AMD64")
        self.assertEqual(profile.server_bin,
                         REPO / "third_party/llama.cpp/build-win/bin/Release/llama-server.exe")
        self.assertEqual(str(profile.model_dir), r"D:\EdgeLog_models\gguf")
        self.assertEqual((profile.threads, profile.port, profile.run_prefix), (16, 8081, "pc_s0"))
        self.assertFalse(profile.telemetry)
        self.assertEqual(profile.evidence_scope, "host_diagnostic_not_pi_evidence")
        # The inherited build-win executable keeps its exact launch command: no offload flag is added and
        # its backend is not asserted to be CPU.
        self.assertEqual(profile.backend, pr.INHERITED)
        self.assertIsNone(profile.gpu_layers)

    def test_mac_cpu_host_needs_no_cuda_and_claims_no_acceleration(self):
        profile = self.resolve(system="Darwin", machine="arm64", thread_probe=lambda: 8)
        self.assertEqual(profile.platform, pr.MAC)
        self.assertEqual(profile.backend, pr.CPU)
        self.assertEqual(profile.server_bin, REPO / "third_party/llama.cpp-mac-cpu/build/bin/llama-server")
        self.assertEqual(profile.model_dir, Path.home() / "EdgeLog_models/gguf")
        self.assertEqual(profile.threads, 8)
        self.assertFalse(profile.telemetry)
        self.assertEqual(profile.describe()["acceleration_claim"],
                         "llama.cpp CPU backend with --n-gpu-layers 0 --no-mmproj-offload (language and "
                         "vision); no GPU/NPU acceleration claimed")
        self.assertEqual(profile.gpu_layers, 0)
        self.assertEqual(profile.family, "host")

    def test_linux_cpu_host_is_not_given_a_windows_executable(self):
        profile = self.resolve(system="Linux", machine="x86_64", thread_probe=lambda: 4)
        self.assertEqual(profile.server_bin, REPO / "third_party/llama.cpp-linux-cpu/build/bin/llama-server")
        self.assertNotIn(".exe", str(profile.server_bin))

    def test_each_backend_gets_its_own_checkout(self):
        cpu = self.resolve(system="Darwin", backend="cpu", thread_probe=lambda: 2)
        metal = self.resolve(system="Darwin", backend="metal", thread_probe=lambda: 2)
        self.assertNotEqual(cpu.server_bin, metal.server_bin)
        self.assertIn("llama.cpp-mac-metal", str(metal.server_bin))
        self.assertEqual(metal.describe()["acceleration_claim"],
                         "llama.cpp Metal backend (macOS GPU); host diagnostic only, not Pi evidence")
        # Neither host checkout is the Pi/Windows checkout that other developers build in.
        for profile in (cpu, metal):
            self.assertNotEqual(profile.build_dir, REPO / "third_party/llama.cpp/build")


class TestOverrides(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 host paths with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def resolve(self, **kwargs):
        kwargs.setdefault("vcgencmd", False)
        kwargs.setdefault("system", "Darwin")
        kwargs.setdefault("thread_probe", lambda: 4)
        return pr.resolve(REPO, **kwargs)

    def test_cuda_is_refused_on_mac_with_the_real_alternatives(self):
        with self.assertRaises(pr.PlatformError) as caught:
            self.resolve(backend="cuda")
        message = str(caught.exception)
        self.assertIn("macOS has no CUDA", message)
        self.assertIn("--backend metal", message)
        self.assertNotIn("MPS", message.replace("never PyTorch MPS", ""))

    def test_metal_is_refused_off_mac(self):
        for system in ("Linux", "Windows"):
            with self.subTest(system=system):
                with self.assertRaisesRegex(pr.PlatformError, "Metal is macOS only"):
                    self.resolve(system=system, backend="metal")

    def test_pi_profile_cannot_be_forced_on_a_host(self):
        with self.assertRaisesRegex(pr.PlatformError, "vcgencmd"):
            self.resolve(platform_override="pi")

    def test_unknown_platform_and_backend_names_are_rejected(self):
        with self.assertRaisesRegex(pr.PlatformError, "Unknown --platform"):
            self.resolve(platform_override="raspberry")
        with self.assertRaisesRegex(pr.PlatformError, "Unknown backend"):
            self.resolve(backend="vulkan")

    def test_paths_with_spaces_survive_resolution(self):
        model_dir = self.root / "EdgeLog models" / "gguf"
        server = self.root / "llama build" / "llama-server"
        server.parent.mkdir(parents=True)
        server.touch()
        model_dir.mkdir(parents=True)
        for name in ("qwen3.5-2b-bf16.gguf", "mmproj-qwen3.5-2b-f16.gguf"):
            (model_dir / name).touch()
        profile = self.resolve(server_bin=server, model_dir=model_dir)
        self.assertEqual(profile.missing_inputs(), [])
        self.assertIn(" ", str(profile.decoder))
        self.assertEqual(profile.decoder.parent, model_dir)
        self.assertIsNone(profile.build_dir)  # an explicit binary has no managed checkout

    def test_directory_and_file_mixups_are_explained(self):
        with self.assertRaisesRegex(pr.PlatformError, "must be the llama-server executable"):
            self.resolve(server_bin=self.root)
        a_file = self.root / "not-a-folder"
        a_file.touch()
        with self.assertRaisesRegex(pr.PlatformError, "must be the folder"):
            self.resolve(model_dir=a_file)

    def test_invalid_thread_and_port_values_are_refused(self):
        with self.assertRaisesRegex(pr.PlatformError, "--threads"):
            self.resolve(threads=-2)
        with self.assertRaisesRegex(pr.PlatformError, "--port"):
            self.resolve(port=99999)

    def test_overrides_are_recorded_for_the_run_manifest(self):
        profile = self.resolve(backend="metal", port=9001, threads=3, model_dir=self.root / "EdgeLog models")
        described = profile.describe()
        self.assertEqual(described["overrides"]["backend"], "metal")
        self.assertEqual(described["overrides"]["port"], "9001")
        self.assertEqual(described["overrides"]["threads"], "3")
        self.assertIn("EdgeLog models", described["overrides"]["model_dir"])
        self.assertNotIn("platform", described["overrides"])  # detected, not overridden
        self.assertEqual(described["detected"]["system"], "Darwin")


class TestMissingInputGuidance(unittest.TestCase):
    def resolve(self, **kwargs):
        return pr.resolve(REPO, vcgencmd=False, system="Darwin", thread_probe=lambda: 4, **kwargs)

    def test_missing_executable_and_models_are_both_reported_with_next_steps(self):
        # Explicit paths, so the result does not depend on whether this host happens to have a build.
        profile = self.resolve(model_dir=Path("/nonexistent host/gguf"),
                               server_bin=Path("/nonexistent host/build/bin/llama-server"))
        missing = profile.missing_inputs()
        self.assertEqual(missing, [profile.server_bin, profile.decoder, profile.mmproj])
        hint = profile.missing_hint(missing)
        self.assertIn("scripts/build_llama.py --backend cpu", hint)
        self.assertIn("--verify-only", hint)
        self.assertIn("import_models.py", hint)
        self.assertIn("--model-dir", hint)

    def test_pi_hint_points_at_the_pi_setup_script(self):
        profile = pr.resolve(REPO, platform_override="pi", vcgencmd=True)
        self.assertIn("scripts/setup_pi.sh", profile.missing_hint([profile.server_bin]))

    def test_no_hint_when_nothing_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "gguf"
            model_dir.mkdir()
            self.assertEqual(self.resolve(model_dir=model_dir).missing_hint([]), "")


if __name__ == "__main__":
    unittest.main()
