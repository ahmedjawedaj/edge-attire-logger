"""Install this repository's `commit-msg` attribution guard, safely.

    python tools/install_git_hooks.py                 # install or update, this clone
    python tools/install_git_hooks.py --check          # report only, write nothing
    python tools/install_git_hooks.py --repo <path>    # install into another checkout

Two files are installed into the hooks directory Git itself resolves:

* `commit-msg` - the wrapper from `.githooks/commit-msg`, made executable.
* `edgelog_attribution_policy.py` - a byte-exact copy of
  `tools/attribution_policy.py`, so the installed hook is self-contained. That
  is what makes `--repo` usable on an unrelated or older checkout: the guard
  works there without copying any application source into it, and without
  breaking ordinary commits on a branch that predates the policy module.

The source files always come from the checkout this script lives in. `--repo`
only chooses *which* hooks directory to write to.

Safety rules
------------
* **A configured `core.hooksPath` is refused, before anything is written.** Git
  would run hooks from there, so copying into `.git/hooks` would silently do
  nothing. This script never changes, unsets or works around your Git
  configuration - it tells you and stops.
* **A file it did not write is never overwritten.** An unrecognised `commit-msg`
  or policy file is left byte-identical, with instructions printed; it may be a
  teammate's own check. Both files are inspected before either is written, so a
  refusal cannot leave a half-installed guard.
* Re-running is idempotent: unchanged files are reported as already current,
  a changed copy of our own files is updated, and a lost executable bit is
  repaired.
* Nothing is written outside the resolved hooks directory, so installing here
  cannot affect unrelated clones.
"""
import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

#: The checkout that owns the canonical sources - this script's own repository.
SOURCE_ROOT = Path(__file__).resolve().parents[1]

HOOK_NAME = 'commit-msg'
#: Deliberately unusual, so the installed policy cannot collide with anything else.
POLICY_NAME = 'edgelog_attribution_policy.py'

#: Present in every wrapper we manage; its absence means a foreign hook.
MARKER = 'edgelog-attribution-guard v1'
#: Present in the canonical policy module, and therefore in our exact copy of it.
POLICY_SENTINEL = "The repository's commit-attribution policy"


def git(args, cwd=None, check=True):
    done = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True)
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def configured_hooks_path(repo=None):
    """`core.hooksPath` from any scope, or '' when the user has not set one."""
    return git(['config', '--get', 'core.hooksPath'], cwd=repo, check=False)


def resolve_hooks_dir(repo=None):
    """Ask Git where this working tree's hooks live, as an absolute path.

    In a linked worktree this is the main checkout's shared `.git/hooks`, which
    is exactly where Git looks for them.
    """
    hooks = git(['rev-parse', '--path-format=absolute', '--git-path', 'hooks'],
                cwd=repo, check=False)
    if hooks:
        return Path(hooks)
    relative = Path(git(['rev-parse', '--git-path', 'hooks'], cwd=repo))
    if relative.is_absolute():
        return relative
    return (Path(git(['rev-parse', '--show-toplevel'], cwd=repo)) / relative).resolve()


def _read(path):
    return path.read_text(encoding='utf-8', errors='replace')


def _executable(path):
    return bool(path.stat().st_mode & stat.S_IXUSR)


def install(repo=None, *, check_only=False):
    """Return (exit status, message). Writes nothing when `check_only` or on refusal."""
    sources = [(HOOK_NAME, SOURCE_ROOT / '.githooks' / HOOK_NAME, MARKER, True),
               (POLICY_NAME, SOURCE_ROOT / 'tools' / 'attribution_policy.py',
                POLICY_SENTINEL, False)]
    absent = [str(source) for _, source, _, _ in sources if not source.is_file()]
    if absent:
        return 1, f"cannot install: missing source file(s) {', '.join(absent)}."

    # Refuse a redirected hooks path before touching the filesystem at all.
    override = configured_hooks_path(repo)
    if override:
        return 1, (f'refusing to install: core.hooksPath is set to {override!r}, so Git runs '
                   f'hooks from there and a copy into the repository hooks directory would '
                   f'never execute.\nNothing was written and your Git configuration was not '
                   f'changed. Either unset it yourself (`git config --unset core.hooksPath`) '
                   f'and re-run, or copy {HOOK_NAME} and {POLICY_NAME} into {override!r} '
                   f'deliberately.')

    hooks_dir = resolve_hooks_dir(repo)
    plan = []
    for name, source, sentinel, executable in sources:
        target = hooks_dir / name
        if target.exists() and sentinel not in _read(target):
            # Checked for both files before either is written: a refusal never
            # leaves a wrapper without its policy, or the other way round.
            return 1, (f'refusing to replace {target}: it was not written by this installer, '
                       f'so it has been left untouched (and so has the rest of the guard). '
                       f'Move or merge it, then re-run this command.')
        plan.append((target, source, executable))

    #: (todo, done) wording for each kind of work, so --check and the real run
    #: describe the same action in the right tense.
    INSTALL = ('install', 'installed')
    UPDATE = ('update', 'updated')
    REPAIR = ('repair the executable bit on', 'repaired the executable bit on')

    work = []
    for target, source, executable in plan:
        if not target.exists():
            work.append((target, source, executable, INSTALL))
        elif _read(target) != _read(source):
            work.append((target, source, executable, UPDATE))
        elif executable and not _executable(target):
            work.append((target, source, executable, REPAIR))
    if not work:
        return 0, f'the attribution guard in {hooks_dir} is already current.'
    if check_only:
        return 1, ('the attribution guard is not current:\n'
                   + '\n'.join(f'  - would {verb[0]} {target}'
                               for target, _, _, verb in work)
                   + '\nRun `python tools/install_git_hooks.py` to fix it.')

    hooks_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for target, source, executable, verb in work:
        shutil.copyfile(source, target)
        if executable:
            target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        done.append(f'  - {verb[1]} {target}')
    return 0, 'attribution guard:\n' + '\n'.join(done)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true',
                        help='report whether the guard is installed and current; write nothing')
    parser.add_argument('--repo', default=None,
                        help='install into this checkout instead of the current one')
    args = parser.parse_args(argv)
    status, message = install(args.repo, check_only=args.check)
    print(message, file=sys.stderr if status else sys.stdout)
    return status


if __name__ == '__main__':
    sys.exit(main())
