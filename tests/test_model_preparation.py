"""Exercise portable model preparation without network, packages or real weights."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_models as prep


class TestModelPreparation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='a2 models with spaces ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payloads = {'qwen3.5-2b-bf16.gguf': b'test decoder',
                         'mmproj-qwen3.5-2b-f16.gguf': b'test vision'}
        self.spec = {'baseline_source_repository': 'Qwen/Qwen3.5-2B',
                     'baseline_source_revision': 'a' * 40, 'converter_commit': 'b' * 40,
                     'artifacts': [{'file': name, 'required_precision': precision,
                                    'bytes': len(self.payloads[name]),
                                    'sha256': hashlib.sha256(self.payloads[name]).hexdigest()}
                                   for name, precision in [('qwen3.5-2b-bf16.gguf', 'BF16'),
                                                           ('mmproj-qwen3.5-2b-f16.gguf', 'F16')]]}
        self.args = argparse.Namespace(model_root=self.root/'models', converter_dir=self.root/'converter',
                                       venv=self.root/'venv', verify_only=False, dry_run=False, download_only=False)

    def write_models(self):
        output = self.args.model_root/'gguf'
        output.mkdir(parents=True)
        for name, content in self.payloads.items(): (output/name).write_bytes(content)
        return output

    def fake_command(self, calls, corrupt=False, fail=False):
        def run(args, *, capture=False, output=None):
            args = [str(x) for x in args]; calls.append(args)
            if '--outfile' in args:
                if fail: raise prep.PreparationError('conversion crashed')
                path = Path(args[args.index('--outfile')+1])
                content = self.payloads['mmproj-qwen3.5-2b-f16.gguf' if '--mmproj' in args
                                        else 'qwen3.5-2b-bf16.gguf']
                path.write_bytes(b'wrong model' if corrupt else content)
            if output: Path(output).write_text('fixture evidence\n')
            return ''
        return run

    def run_preparation(self, calls, **fake_options):
        with patch.object(prep, 'ensure_converter') as converter, \
             patch.object(prep, 'ensure_environment', return_value=Path('/fake env/bin/python')), \
             patch.object(prep, 'download_source') as download, \
             patch.object(prep, 'command', side_effect=self.fake_command(calls, **fake_options)):
            prep.prepare(self.args, self.spec)
            return converter, download

    def test_dry_run_has_no_network_or_filesystem_writes(self):
        self.args.dry_run = True
        with patch.object(prep, 'command') as command, patch.object(prep, 'download_source') as download, \
             contextlib.redirect_stdout(io.StringIO()) as stdout:
            prep.prepare(self.args, self.spec)
        command.assert_not_called(); download.assert_not_called()
        self.assertFalse(self.args.model_root.exists())
        plan = json.loads(stdout.getvalue())
        self.assertFalse(plan['cuda_required'])
        self.assertEqual(plan['model_revision'], self.spec['baseline_source_revision'])

    def test_verify_only_needs_no_environment_or_download(self):
        self.write_models(); self.args.verify_only = True
        with patch.object(prep, 'ensure_environment') as environment, patch.object(prep, 'download_source') as download:
            prep.prepare(self.args, self.spec)
        environment.assert_not_called(); download.assert_not_called()

    def test_verify_missing_or_wrong_model_fails(self):
        self.args.verify_only = True
        with self.assertRaisesRegex(prep.PreparationError, 'Missing model'):
            prep.prepare(self.args, self.spec)
        output = self.write_models()
        (output/'qwen3.5-2b-bf16.gguf').write_bytes(b'bad')
        with self.assertRaisesRegex(prep.PreparationError, 'does not match'):
            prep.prepare(self.args, self.spec)

    def test_valid_existing_pair_skips_download_and_setup(self):
        self.write_models()
        with patch.object(prep, 'ensure_converter') as converter, patch.object(prep, 'download_source') as download:
            prep.prepare(self.args, self.spec)
        converter.assert_not_called(); download.assert_not_called()

    def test_bad_existing_final_file_is_never_overwritten(self):
        output = self.write_models(); target = output/'qwen3.5-2b-bf16.gguf'
        target.write_bytes(b'wrong existing file')
        with patch.object(prep, 'ensure_converter') as converter:
            with self.assertRaisesRegex(prep.PreparationError, 'does not match'):
                prep.prepare(self.args, self.spec)
        converter.assert_not_called()
        self.assertEqual(target.read_bytes(), b'wrong existing file')

    def test_download_passes_revision_and_spaced_path_as_separate_arguments(self):
        with patch.object(prep, 'command') as command:
            prep.download_source(Path('/python with spaces'), self.spec, self.root/'source with spaces')
        args = command.call_args.args[0]
        self.assertEqual(args[-3:], [self.spec['baseline_source_repository'],
                                    self.spec['baseline_source_revision'], self.root/'source with spaces'])

    def test_linux_environment_explicitly_uses_cpu_torch(self):
        python = self.args.venv/'bin/python'; python.parent.mkdir(parents=True); python.touch()
        with patch.object(prep.platform, 'system', return_value='Linux'), patch.object(prep, 'command') as command:
            prep.ensure_environment(self.args.venv, self.args.converter_dir)
        calls = [[str(x) for x in call.args[0]] for call in command.call_args_list]
        self.assertTrue(any('https://download.pytorch.org/whl/cpu' in call and 'torch==2.11.0' in call
                            for call in calls))

    def test_pip_ignores_unrelated_indexes_but_preserves_network_certificates(self):
        inherited = {'PIP_CONFIG_FILE': '/unrelated/pip.conf',
                     'PIP_INDEX_URL': 'https://unavailable.invalid/simple',
                     'PIP_EXTRA_INDEX_URL': 'https://private.invalid/simple',
                     'PIP_FIND_LINKS': '/unrelated/packages', 'PIP_NO_INDEX': '1',
                     'HTTPS_PROXY': 'https://proxy.example', 'PIP_CERT': '/company/ca.pem'}
        with patch.dict(os.environ, inherited), \
             patch.object(prep.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as run:
            prep.command(['/python with spaces', '-m', 'pip', 'install', 'example'])
        env = run.call_args.kwargs['env']
        self.assertEqual(env['PIP_CONFIG_FILE'], os.devnull)
        for key in ('PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_FIND_LINKS', 'PIP_NO_INDEX'):
            self.assertNotIn(key, env)
        self.assertEqual(env['HTTPS_PROXY'], inherited['HTTPS_PROXY'])
        self.assertEqual(env['PIP_CERT'], inherited['PIP_CERT'])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')

    def test_broken_package_import_stops_before_large_download(self):
        python = self.args.venv/'bin/python'; python.parent.mkdir(parents=True); python.touch()
        def run(args, **kwargs):
            if '-c' in args and 'import gguf' in args[-1]:
                raise prep.PreparationError('gguf import failed after installation')
            return ''
        with patch.object(prep, 'ensure_converter'), \
             patch.object(prep, 'command', side_effect=run), \
             patch.object(prep, 'download_source') as download:
            with self.assertRaisesRegex(prep.PreparationError, 'gguf import failed'):
                prep.prepare(self.args, self.spec)
        download.assert_not_called()

    def test_workflow_keeps_exact_formats_and_publishes_only_verified_files(self):
        calls = []; converter, download = self.run_preparation(calls)
        converter.assert_called_once_with(self.args.converter_dir, self.spec['converter_commit'])
        download.assert_called_once()
        conversions = [call for call in calls if '--outfile' in call]
        self.assertEqual(len(conversions), 2)
        self.assertEqual(conversions[0][conversions[0].index('--outtype')+1], 'bf16')
        self.assertEqual(conversions[1][conversions[1].index('--outtype')+1], 'f16')
        self.assertIn('--mmproj', conversions[1])
        report = json.loads((self.args.model_root/'gguf/preparation.json').read_text())
        self.assertEqual(report['status'], 'verified')
        for item in self.spec['artifacts']:
            prep.verify_artifact(self.args.model_root/'gguf'/item['file'], item)

    def test_hash_mismatch_never_publishes_untrusted_final_output(self):
        with self.assertRaisesRegex(prep.PreparationError, 'does not match'):
            self.run_preparation([], corrupt=True)
        output = self.args.model_root/'gguf'
        self.assertFalse((output/'qwen3.5-2b-bf16.gguf').exists())
        self.assertTrue((output/'qwen3.5-2b-bf16.partial.gguf').exists())
        report = json.loads((output/'preparation.json').read_text())
        self.assertEqual(report['status'], 'blocked_hash_mismatch')
        self.assertEqual(report['failure']['artifact'], 'qwen3.5-2b-bf16.gguf')
        self.assertIn('Actual SHA-256:', report['failure']['reason'])

    def test_existing_partial_is_rejected_before_setup_or_download(self):
        output = self.args.model_root/'gguf'; output.mkdir(parents=True)
        partial = output/'qwen3.5-2b-bf16.partial.gguf'; partial.write_bytes(b'keep for inspection')
        with patch.object(prep, 'ensure_converter') as converter, patch.object(prep, 'download_source') as download:
            with self.assertRaisesRegex(prep.PreparationError, 'unfinished conversion'):
                prep.prepare(self.args, self.spec)
        converter.assert_not_called(); download.assert_not_called()
        self.assertEqual(partial.read_bytes(), b'keep for inspection')

    def test_partial_pair_reuses_verified_decoder(self):
        output = self.args.model_root/'gguf'; output.mkdir(parents=True)
        decoder = output/'qwen3.5-2b-bf16.gguf'; decoder.write_bytes(self.payloads[decoder.name])
        calls = []; self.run_preparation(calls)
        conversions = [call for call in calls if '--outfile' in call]
        self.assertEqual(len(conversions), 1)
        self.assertIn('--mmproj', conversions[0])
        self.assertEqual(decoder.read_bytes(), self.payloads[decoder.name])

    def test_failed_converter_does_not_publish_a_final_file(self):
        with self.assertRaisesRegex(prep.PreparationError, 'conversion crashed'):
            self.run_preparation([], fail=True)
        self.assertFalse((self.args.model_root/'gguf/qwen3.5-2b-bf16.gguf').exists())

    def test_dirty_existing_converter_is_not_reset(self):
        self.args.converter_dir.mkdir(); (self.args.converter_dir/'.git').mkdir()
        calls = []
        def run(args, **kwargs):
            calls.append(args)
            if args[-1] == 'origin': return prep.CONVERTER_URL
            if args[-1] == 'HEAD': return self.spec['converter_commit']
            return ' M converter.py'
        with patch.object(prep, 'command', side_effect=run):
            with self.assertRaisesRegex(prep.PreparationError, 'contains changes'):
                prep.ensure_converter(self.args.converter_dir, self.spec['converter_commit'])
        self.assertFalse(any('checkout' in call or 'reset' in call for call in calls))

    def test_download_only_does_not_convert(self):
        self.args.download_only = True; calls=[]
        self.run_preparation(calls)
        self.assertFalse(any('--outfile' in call for call in calls))
        self.assertEqual(json.loads((self.args.model_root/'gguf/preparation.json').read_text())['status'], 'source_downloaded')


if __name__ == '__main__':
    unittest.main()
