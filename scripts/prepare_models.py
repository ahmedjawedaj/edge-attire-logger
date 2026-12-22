#!/usr/bin/env python3
"""Prepare the prescribed B0 model files on Linux/macOS; no GPU is needed.

The default creates a conversion venv, gets the exact converter revision,
downloads the exact Hugging Face source revision, converts BF16/F16 GGUF files
and checks them against manifests/models.json. No inference runtime is built.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTER_URL = 'https://github.com/ggml-org/llama.cpp.git'
HUB_VERSION = '0.36.2'


class PreparationError(RuntimeError):
    pass


def command(args, *, capture=False, output=None):
    """Execute argument arrays without a shell, including paths with spaces."""
    args = [str(arg) for arg in args]
    print('+ ' + shlex.join(args), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    if len(args) >= 3 and args[1:3] == ['-m', 'pip']:
        # Do not inherit stale/private indexes (e.g. an unavailable NVIDIA index)
        # from another project. Keep proxy/certificate environment settings.
        env['PIP_CONFIG_FILE'] = os.devnull
        for key in ('PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_FIND_LINKS', 'PIP_NO_INDEX'):
            env.pop(key, None)
    if output:
        with Path(output).open('w') as stream:
            result = subprocess.run(args, env=env, stdout=stream, check=False)
    else:
        result = subprocess.run(args, env=env, text=True, capture_output=capture, check=False)
    if result.returncode:
        detail = (result.stderr or '').strip() if capture else ''
        raise PreparationError(f'Command failed ({result.returncode}): {shlex.join(args)} {detail}')
    return result.stdout.strip() if capture else ''


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_spec():
    path = REPO_ROOT / 'manifests/models.json'
    spec = json.loads(path.read_text())
    if (spec['baseline_source_repository'] != 'Qwen/Qwen3.5-2B'
            or len(spec['baseline_source_revision']) != 40
            or spec['converter_commit'] != spec['llama_cpp_commit']):
        raise PreparationError(f'Unexpected baseline model/converter specification in {path}')
    expected = {'qwen3.5-2b-bf16.gguf': 'BF16', 'mmproj-qwen3.5-2b-f16.gguf': 'F16'}
    artifacts = {artifact['file']: artifact for artifact in spec['artifacts']}
    if set(artifacts) != set(expected):
        raise PreparationError('Expected exactly the prescribed BF16 decoder and F16 vision artifacts')
    for name, precision in expected.items():
        artifact = artifacts[name]
        if artifact['required_precision'] != precision or len(artifact['sha256']) != 64:
            raise PreparationError(f'Invalid precision/hash specification: {name}')
    return spec


def verify_artifact(path, artifact):
    path = Path(path)
    if not path.is_file():
        raise PreparationError(f'Missing model: {path}')
    actual = sha256(path)
    if path.stat().st_size != artifact['bytes'] or actual != artifact['sha256']:
        raise PreparationError(f'Model does not match the frozen manifest: {path}\n'
                               f'Expected bytes: {artifact["bytes"]}; actual bytes: {path.stat().st_size}\n'
                               f'Expected SHA-256: {artifact["sha256"]}\nActual SHA-256:   {actual}\n'
                               'Keep it aside for inspection; do not edit the baseline manifest to accept it.')
    return actual


def write_checksum(path, digest):
    path = Path(path)
    path.with_name(path.name + '.sha256').write_text(f'{digest}  {path.name}\n')


def ensure_converter(directory, commit):
    """Use a dedicated clean checkout, never reset a teammate's runtime build."""
    directory = Path(directory)
    if directory.exists():
        if not (directory / '.git').is_dir():
            raise PreparationError(f'Converter directory already exists without Git: {directory}. '
                                   'Choose a new --converter-dir.')
        remote = command(['git', '-C', directory, 'remote', 'get-url', 'origin'], capture=True)
        if remote.removesuffix('.git') != CONVERTER_URL.removesuffix('.git'):
            raise PreparationError(f'Unexpected converter remote: {remote}')
        if command(['git', '-C', directory, 'rev-parse', 'HEAD'], capture=True) != commit:
            raise PreparationError('Converter checkout has a different revision. Use a new --converter-dir; '
                                   'the script will not reset existing work.')
        if command(['git', '-C', directory, 'status', '--porcelain'], capture=True):
            raise PreparationError('Converter checkout contains changes. Use a clean --converter-dir.')
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    command(['git', 'init', str(directory)])
    command(['git', '-C', directory, 'remote', 'add', 'origin', CONVERTER_URL])
    command(['git', '-C', directory, 'fetch', '--depth', '1', 'origin', commit])
    command(['git', '-C', directory, 'checkout', '--detach', commit])
    if command(['git', '-C', directory, 'rev-parse', 'HEAD'], capture=True) != commit:
        raise PreparationError('Fetched converter revision does not match the model manifest')


def ensure_environment(directory, converter):
    directory = Path(directory)
    python = directory / 'bin/python'
    if not python.is_file():
        if directory.exists():
            raise PreparationError(f'Incomplete conversion environment at {directory}; '
                                   'choose another --venv path or repair it.')
        command([sys.executable, '-m', 'venv', directory])
    command([python, '-m', 'pip', '--version'])
    requirements = converter / 'requirements/requirements-convert_hf_to_gguf.txt'
    # Install CPU torch explicitly on Linux so pip does not pull NVIDIA libraries.
    if platform.system() == 'Linux':
        command([python, '-m', 'pip', 'install', '--index-url',
                 'https://download.pytorch.org/whl/cpu', 'torch==2.11.0'])
    command([python, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple', '-r', requirements,
             f'huggingface_hub[hf_xet]=={HUB_VERSION}'])
    # Use gguf from the exact converter checkout, not a newer PyPI implementation.
    # Install a normal wheel: editable .pth files can be ignored when macOS
    # marks them hidden, even though pip reports a successful installation.
    command([python, '-m', 'pip', 'install', '--no-deps', '--force-reinstall', converter / 'gguf-py'])
    command([python, '-c', 'import gguf, torch, transformers, huggingface_hub'])
    return python


def download_source(python, spec, destination):
    snippet = ('import sys; from huggingface_hub import snapshot_download; '
               'snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])')
    command([python, '-c', snippet, spec['baseline_source_repository'],
             spec['baseline_source_revision'], destination])


def prepare(args, spec):
    output = args.model_root / 'gguf'
    artifacts = spec['artifacts']
    if args.verify_only:
        for artifact in artifacts:
            verify_artifact(output / artifact['file'], artifact)
        print(f'PASS: both B0 models match manifests/models.json in {output}')
        return
    if args.dry_run:
        print(json.dumps({'model': spec['baseline_source_repository'],
                          'model_revision': spec['baseline_source_revision'],
                          'converter_commit': spec['converter_commit'],
                          'converter_dir': str(args.converter_dir), 'venv': str(args.venv),
                          'source_dir': str(args.model_root / 'hf/Qwen3.5-2B'),
                          'outputs': [str(output / item['file']) for item in artifacts],
                          'action': 'download only' if args.download_only else 'download, convert BF16/F16 and verify',
                          'cuda_required': False, 'side_effects': 'none in dry-run mode'}, indent=2))
        return
    # Valid existing outputs need no dependency installation or downloads.
    if not args.download_only:
        for artifact in artifacts:
            existing = output / artifact['file']
            if existing.exists():
                verify_artifact(existing, artifact)  # never overwrite a mismatched final artifact
            partial = output / (existing.stem + '.partial.gguf')
            if not existing.exists() and partial.exists():
                raise PreparationError(f'An unfinished conversion exists: {partial}. '
                                       'Inspect/move it aside before retrying; it will not be silently overwritten.')
        if all((output / item['file']).is_file() for item in artifacts):
            for artifact in artifacts:
                target = output / artifact['file']
                write_checksum(target, artifact['sha256'])
            print(f'Already prepared: both model hashes match in {output}')
            return
    if platform.system() not in ('Linux', 'Darwin'):
        raise PreparationError('Use prepare_models.ps1 on Windows; this helper targets Linux/macOS.')
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        raise PreparationError('Use Python 3.10-3.13 (3.11 recommended) for the pinned conversion dependencies. '
                               'Set EDGELOG_MODEL_PYTHON=python3.11 before calling the shell script.')
    if shutil.which('git') is None:
        raise PreparationError('Install Git first; see the README prerequisites.')
    ensure_converter(args.converter_dir, spec['converter_commit'])
    python = ensure_environment(args.venv, args.converter_dir)
    source = args.model_root / 'hf/Qwen3.5-2B'
    download_source(python, spec, source)
    output.mkdir(parents=True, exist_ok=True)
    evidence = {'source_repository': spec['baseline_source_repository'],
                'source_revision': spec['baseline_source_revision'],
                'converter_commit': spec['converter_commit'],
                'platform': platform.platform(), 'host_python': sys.version,
                'outputs': [], 'status': 'source_downloaded'}
    record = output / 'preparation.json'
    command([python, '-m', 'pip', 'freeze'], output=output / 'conversion_requirements.txt')
    record.write_text(json.dumps(evidence, indent=2) + '\n')
    if args.download_only:
        print(f'Source downloaded to {source}. Rerun without --download-only to convert and verify.')
        return
    for artifact in artifacts:
        target = output / artifact['file']
        if target.is_file():
            digest = verify_artifact(target, artifact)
            write_checksum(target, digest)
            evidence['outputs'].append({'file': target.name, 'sha256': digest, 'reused': True})
            continue
        partial = output / (target.stem + '.partial.gguf')
        if partial.exists():
            raise PreparationError(f'An unfinished conversion exists: {partial}. '
                                   'Inspect/move it aside before retrying; it will not be silently overwritten.')
        flags = ['--outtype', 'bf16'] if artifact['required_precision'] == 'BF16' else ['--mmproj', '--outtype', 'f16']
        conversion = [str(python), str(args.converter_dir / 'convert_hf_to_gguf.py'),
                      str(source), *flags, '--outfile', str(partial)]
        command(conversion)
        try:
            digest = verify_artifact(partial, artifact)
        except PreparationError as exc:
            evidence['status'] = 'blocked_hash_mismatch'
            evidence['failure'] = {'artifact': target.name, 'candidate_path': str(partial),
                                   'reason': str(exc)}
            record.write_text(json.dumps(evidence, indent=2) + '\n')
            raise
        dump = args.converter_dir / 'gguf-py/gguf/scripts/gguf_dump.py'
        command([python, dump, '--no-tensors', partial], output=output / (target.name + '.metadata.txt'))
        command([python, dump, partial], output=output / (target.name + '.dump.txt'))
        partial.replace(target)
        write_checksum(target, digest)
        (output / (target.name + '.convert.json')).write_text(json.dumps({
            'command': conversion, 'source_revision': spec['baseline_source_revision'],
            'converter_commit': spec['converter_commit'], 'published_output': str(target)
        }, indent=2) + '\n')
        evidence['outputs'].append({'file': target.name, 'sha256': digest, 'reused': False})
        record.write_text(json.dumps(evidence, indent=2) + '\n')
    for artifact in artifacts:
        verify_artifact(output / artifact['file'], artifact)
    evidence['status'] = 'verified'
    record.write_text(json.dumps(evidence, indent=2) + '\n')
    print(f'PASS: both B0 models prepared and verified in {output}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, default=Path.home() / 'EdgeLog_models',
                        help='source goes in hf/ and converted files in gguf/ (default: ~/EdgeLog_models)')
    parser.add_argument('--converter-dir', type=Path, default=REPO_ROOT / 'third_party/llama.cpp-model-convert')
    parser.add_argument('--venv', type=Path, default=REPO_ROOT / '.venv-models')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--download-only', action='store_true', help='prepare dependencies and download source without converting')
    modes.add_argument('--verify-only', action='store_true', help='check existing GGUF files with no network/dependency installation')
    modes.add_argument('--dry-run', action='store_true', help='show pins/paths without network, writes or installation')
    args = parser.parse_args(argv)
    for name in ('model_root', 'converter_dir', 'venv'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    try:
        prepare(args, load_spec())
    except (PreparationError, OSError, ValueError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
