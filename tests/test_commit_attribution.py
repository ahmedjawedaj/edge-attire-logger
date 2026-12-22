"""Tests for the commit-attribution guard, against real temporary Git repositories.

Standard-library unittest only; no network. Every test that claims a commit is
accepted or rejected actually runs `git commit` through the installed
`commit-msg` hook, so a broken hook fails here rather than in someone's clone.

The temporary repositories deliberately do **not** contain the EdgeLog sources.
That is the situation the guard has to survive: the maintainer installs it into several
existing project clones, and the hook must keep working there without the
policy module being present in those working trees.

    python -m unittest discover -s tests -p 'test_commit_attribution.py' -v
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import attribution_policy  # noqa: E402
import install_git_hooks  # noqa: E402

HUMAN = ('the maintainer Jawed', 'maintainer@example.com')
CLAUDE_TRAILER = 'Co-authored-by: Claude <noreply@anthropic.com>'
CANONICAL_POLICY = ROOT / 'tools' / 'attribution_policy.py'
CANONICAL_WRAPPER = ROOT / '.githooks' / 'commit-msg'


class TempRepo:
    """A throwaway repository, isolated from user config and without our sources."""

    def __init__(self):
        self.path = Path(tempfile.mkdtemp(prefix='attribution-'))
        self.env = dict(os.environ)
        # Ignore the developer's own ~/.gitconfig and /etc/gitconfig: a local
        # commit.gpgsign or core.hooksPath must not change the result here.
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
                        GIT_CONFIG_NOSYSTEM='1', GIT_TERMINAL_PROMPT='0')
        self.env.pop('GIT_DIR', None)
        self.git('init', '-b', 'main')
        self.git('config', 'user.name', HUMAN[0])
        self.git('config', 'user.email', HUMAN[1])
        self.git('config', 'commit.gpgsign', 'false')

    def git(self, *args, env=None, check=True):
        used = dict(self.env)
        used.update(env or {})
        return subprocess.run(['git', *args], cwd=self.path, env=used,
                              capture_output=True, text=True, check=check)

    def install(self, **kwargs):
        return install_git_hooks.install(str(self.path), **kwargs)

    def hooks_dir(self):
        return self.path / '.git' / 'hooks'

    def hook(self):
        return self.hooks_dir() / install_git_hooks.HOOK_NAME

    def installed_policy(self):
        return self.hooks_dir() / install_git_hooks.POLICY_NAME

    def commit(self, message, name=None, filename=None, env=None, verify=True):
        """Try to commit; return the CompletedProcess without raising."""
        target = filename or f'file-{abs(hash(message)) % 10 ** 6}.txt'
        (self.path / target).write_text(message)
        self.git('add', target)
        args = ['commit', '-m', message]
        if not verify:
            args.append('--no-verify')
        if name:
            env = dict(env or {}, GIT_AUTHOR_NAME=name[0], GIT_AUTHOR_EMAIL=name[1])
        return self.git(*args, env=env, check=False)

    def cleanup(self):
        shutil.rmtree(self.path, ignore_errors=True)


class GuardedCommits(unittest.TestCase):
    """End-to-end: the installed hook decides whether `git commit` succeeds."""

    def setUp(self):
        self.repo = TempRepo()
        self.addCleanup(self.repo.cleanup)
        status, message = self.repo.install()
        self.assertEqual(status, 0, message)

    def assertAccepted(self, done):
        self.assertEqual(done.returncode, 0,
                         f'commit should have been accepted:\n{done.stderr}')

    def assertRejected(self, done, because):
        self.assertNotEqual(done.returncode, 0, 'commit should have been refused')
        self.assertIn(because, done.stderr)
        self.assertIn('attribution policy', done.stderr)

    def test_the_hook_works_where_the_policy_module_is_not_in_the_working_tree(self):
        """The case that matters for other project clones and older branches."""
        self.assertFalse((self.repo.path / 'tools' / 'attribution_policy.py').exists())
        self.assertAccepted(self.repo.commit('An ordinary commit in another project'))
        self.assertRejected(self.repo.commit(f'Credit the assistant\n\n{CLAUDE_TRAILER}\n'),
                            'credits Claude/Anthropic')

    def test_an_ordinary_human_commit_is_accepted(self):
        self.assertAccepted(self.repo.commit('Resolve the task index conflicts'))

    def test_a_claude_primary_author_is_refused(self):
        done = self.repo.commit('Resolve the task index conflicts',
                                name=('Claude', 'noreply@anthropic.com'))
        self.assertRejected(done, 'the primary author')
        self.assertEqual(self.repo.git('rev-list', '--count', '--all').stdout.strip(), '0',
                         'nothing may be committed when the hook refuses')

    def test_claude_code_as_author_is_refused(self):
        done = self.repo.commit('Write the docs', name=('Claude Code', 'bot@anthropic.com'))
        self.assertRejected(done, 'the primary author')

    def test_an_ai_co_author_trailer_is_refused(self):
        done = self.repo.commit(f'Split the task definitions\n\n{CLAUDE_TRAILER}\n')
        self.assertRejected(done, 'credits Claude/Anthropic')

    def test_a_generated_with_footer_is_refused(self):
        done = self.repo.commit('Split the task definitions\n\n'
                                '🤖 Generated with [Claude Code](https://claude.com/claude-code)\n')
        self.assertRejected(done, 'generated-with footer')

    def test_a_session_trailer_is_refused(self):
        done = self.repo.commit('Split the task definitions\n\n'
                                'Claude-Session: https://claude.ai/chat/abc-123\n')
        self.assertRejected(done, 'Claude/Anthropic footer')

    def test_a_bare_session_link_footer_is_refused(self):
        done = self.repo.commit('Split the task definitions\n\n'
                                'https://claude.ai/chat/abc-123\n')
        self.assertRejected(done, 'stands alone as a footer')

    def test_a_human_co_author_is_kept(self):
        done = self.repo.commit('Add the passage validator\n\n'
                                'Co-authored-by: Teammate Two <two@example.com>\n')
        self.assertAccepted(done)
        body = self.repo.git('show', '-s', '--format=%B', 'HEAD').stdout
        self.assertIn('Co-authored-by: Teammate Two <two@example.com>', body)

    def test_a_human_whose_name_resembles_the_assistant_is_not_blocked(self):
        done = self.repo.commit('Measure the BASE-04 resolution cost',
                                name=('Claude Smith', 'claude.smith@example.com'))
        self.assertAccepted(done)

    def test_legitimate_automation_is_not_blocked(self):
        """This guard is about Claude/Anthropic credit, not a general bot ban."""
        done = self.repo.commit(
            'Bump actions/checkout\n\n'
            'Co-authored-by: dependabot[bot] '
            '<49699333+dependabot[bot]@users.noreply.github.com>\n',
            name=('dependabot[bot]', '49699333+dependabot[bot]@users.noreply.github.com'))
        self.assertAccepted(done)

    def test_prose_about_the_tooling_is_allowed(self):
        """Documenting that we use Claude Code is not the same as crediting it."""
        done = self.repo.commit(
            'Document how Claude Code drives tools/render_tasks.py\n\n'
            'Teammates run Claude Code locally; the generated TASKS.md is still\n'
            'reviewed by a human before the PR, and the files live under\n'
            'claude_agents/task-simplification. The API notes are at\n'
            'https://docs.anthropic.com/en/api/messages\n')
        self.assertAccepted(done)


class RangeChecksForCI(unittest.TestCase):
    """`--range base..head` must judge the new commits and only the new commits."""

    def setUp(self):
        self.repo = TempRepo()
        self.addCleanup(self.repo.cleanup)

    def test_legacy_base_history_is_not_re_reported(self):
        # A legacy commit, created before the guard existed, still carrying AI credit.
        self.repo.commit(f'Legacy work from before the guard\n\n{CLAUDE_TRAILER}\n',
                         verify=False)
        base = self.repo.git('rev-parse', 'HEAD').stdout.strip()
        self.assertEqual(self.repo.install()[0], 0)
        self.repo.commit('A clean commit on top of the legacy base')
        head = self.repo.git('rev-parse', 'HEAD').stdout.strip()

        inside = attribution_policy.check_range(f'{base}..{head}', str(self.repo.path))
        self.assertEqual([problems for _, problems in inside], [[]])
        self.assertEqual(
            attribution_policy.main(['--range', f'{base}..{head}', '--repo',
                                     str(self.repo.path)]), 0)

        # The legacy commit is only reported when it is itself inside the range.
        everything = attribution_policy.check_range(head, str(self.repo.path))
        self.assertTrue(any(problems for _, problems in everything))

    def test_new_ai_credit_is_blocked_even_when_the_hook_was_bypassed(self):
        self.repo.commit('Base commit')
        base = self.repo.git('rev-parse', 'HEAD').stdout.strip()
        self.assertEqual(self.repo.install()[0], 0)
        done = self.repo.commit(f'Sneak past the hook\n\n{CLAUDE_TRAILER}\n', verify=False)
        self.assertEqual(done.returncode, 0, 'the bypass itself succeeds; CI is the backstop')
        head = self.repo.git('rev-parse', 'HEAD').stdout.strip()

        results = attribution_policy.check_range(f'{base}..{head}', str(self.repo.path))
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0][1])
        self.assertEqual(
            attribution_policy.main(['--range', f'{base}..{head}', '--repo',
                                     str(self.repo.path)]), 1)


class Installer(unittest.TestCase):
    def setUp(self):
        self.repo = TempRepo()
        self.addCleanup(self.repo.cleanup)

    def test_it_installs_the_wrapper_and_an_exact_copy_of_the_policy(self):
        status, message = self.repo.install()
        self.assertEqual(status, 0, message)
        self.assertEqual(self.repo.hook().read_text(), CANONICAL_WRAPPER.read_text())
        self.assertEqual(self.repo.installed_policy().read_text(),
                         CANONICAL_POLICY.read_text(),
                         'the installed policy must be the same file, not a second copy '
                         'of the rules that can drift')
        self.assertTrue(os.access(self.repo.hook(), os.X_OK))

    def test_install_then_check_is_idempotent(self):
        self.assertIn('installed', self.repo.install()[1])
        again_status, again_message = self.repo.install()
        self.assertEqual(again_status, 0)
        self.assertIn('already current', again_message)
        self.assertEqual(self.repo.install(check_only=True)[0], 0)

    def test_check_reports_a_missing_guard_without_writing_one(self):
        status, message = self.repo.install(check_only=True)
        self.assertEqual(status, 1)
        self.assertIn('would install', message)
        self.assertFalse(self.repo.hook().exists())
        self.assertFalse(self.repo.installed_policy().exists())

    def test_check_fails_on_a_non_executable_hook_and_install_repairs_it(self):
        self.repo.install()
        self.repo.hook().chmod(0o644)
        status, message = self.repo.install(check_only=True)
        self.assertEqual(status, 1)
        self.assertIn('executable bit', message)
        self.assertFalse(os.access(self.repo.hook(), os.X_OK))

        status, message = self.repo.install()
        self.assertEqual(status, 0, message)
        self.assertTrue(os.access(self.repo.hook(), os.X_OK))

    def test_an_out_of_date_managed_copy_is_updated(self):
        self.repo.install()
        for target in (self.repo.hook(), self.repo.installed_policy()):
            with self.subTest(target.name):
                target.write_text(target.read_text() + '\n# an older managed revision\n')
                self.assertEqual(self.repo.install(check_only=True)[0], 1)
                status, message = self.repo.install()
                self.assertEqual(status, 0)
                self.assertIn('updated', message)
        self.assertEqual(self.repo.hook().read_text(), CANONICAL_WRAPPER.read_text())
        self.assertEqual(self.repo.installed_policy().read_text(), CANONICAL_POLICY.read_text())

    def test_an_unknown_existing_hook_is_refused_and_preserved(self):
        foreign = '#!/bin/sh\necho "a teammate\'s own check"\nexit 0\n'
        self.repo.hooks_dir().mkdir(parents=True, exist_ok=True)
        self.repo.hook().write_text(foreign)
        status, message = self.repo.install()
        self.assertEqual(status, 1)
        self.assertIn('refusing to replace', message)
        self.assertEqual(self.repo.hook().read_text(), foreign,
                         'a foreign hook must be left byte-identical')
        self.assertFalse(self.repo.installed_policy().exists(),
                         'a refusal must not leave half of the guard behind')

    def test_an_unknown_policy_file_is_refused_before_the_wrapper_is_written(self):
        foreign = '# someone else owns this file\n'
        self.repo.hooks_dir().mkdir(parents=True, exist_ok=True)
        self.repo.installed_policy().write_text(foreign)
        status, message = self.repo.install()
        self.assertEqual(status, 1)
        self.assertIn('refusing to replace', message)
        self.assertEqual(self.repo.installed_policy().read_text(), foreign)
        self.assertFalse(self.repo.hook().exists(),
                         'the wrapper must not be installed when the policy cannot be')

    def test_a_configured_hooks_path_is_refused_before_any_write(self):
        """Git would run hooks from core.hooksPath, so installing elsewhere is a lie."""
        custom = self.repo.path / 'custom-hooks'
        custom.mkdir()
        self.repo.git('config', 'core.hooksPath', str(custom))

        status, message = self.repo.install()
        self.assertEqual(status, 1)
        self.assertIn('refusing to install', message)
        self.assertIn('core.hooksPath', message)
        self.assertEqual(sorted(path.name for path in custom.iterdir()), [],
                         'the shared custom hooks directory must be left untouched')
        self.assertFalse(self.repo.hook().exists(),
                         'nothing may be written into the ignored hooks directory')
        self.assertEqual(self.repo.install(check_only=True)[0], 1)
        self.assertEqual(
            self.repo.git('config', '--get', 'core.hooksPath').stdout.strip(), str(custom),
            'the installer must not change or unset the user Git configuration')

    def test_it_never_sets_core_hookspath(self):
        self.repo.install()
        self.assertEqual(
            self.repo.git('config', '--get', 'core.hooksPath', check=False).stdout.strip(), '')

    def test_it_installs_into_the_shared_hooks_dir_from_a_linked_worktree(self):
        self.repo.commit('Base commit', verify=False)
        linked = self.repo.path.parent / (self.repo.path.name + '-wt')
        self.addCleanup(shutil.rmtree, linked, True)
        self.repo.git('worktree', 'add', str(linked), '-b', 'side')
        status, message = install_git_hooks.install(str(linked))
        self.assertEqual(status, 0, message)
        self.assertTrue(self.repo.hook().is_file(),
                        "a worktree must install into the main checkout's .git/hooks")
        self.assertTrue(self.repo.installed_policy().is_file())


class PolicyUnits(unittest.TestCase):
    """Direct checks on the shared module, including the shapes it must not flag."""

    def test_parse_ident(self):
        self.assertEqual(attribution_policy.parse_ident('the maintainer Jawed <a@b.c> 1700 +0500'),
                         ('the maintainer Jawed', 'a@b.c'))

    def test_people_and_other_automation_are_never_flagged(self):
        for name, email in (('Claudia Rivera', 'claudia@example.com'),
                            ('Claude Smith', 'claude.smith@example.com'),
                            ('Devin Smith', 'devin.smith@example.com'),
                            ('Aiden Khan', 'aiden@example.com'),
                            ('Sonnet Fernandes', 'sonnet.f@example.com'),
                            ('dependabot[bot]',
                             '49699333+dependabot[bot]@users.noreply.github.com'),
                            ('github-actions[bot]',
                             '41898282+github-actions[bot]@users.noreply.github.com'),
                            ('Course Account', 'course@example.edu')):
            with self.subTest(name):
                self.assertEqual(attribution_policy.problems_with_author(name, email), [],
                                 'only the Claude/Anthropic assistant may be refused')

    def test_the_assistant_identity_is_flagged_in_its_usual_forms(self):
        for name, email in (('Claude', 'noreply@anthropic.com'),
                            ('Claude', 'someone@example.com'),
                            ('Claude Code', 'x@example.com'),
                            ('Claude Code (Anthropic)', 'x@example.com'),
                            ('claude-code[bot]', 'x@example.com'),
                            ('Claude Sonnet 4.5', 'x@example.com'),
                            ('Claude Opus', 'x@example.com'),
                            ('Anthropic', 'x@example.com'),
                            ('Anthropic, PBC', 'x@example.com'),
                            ('A Teammate', 'teammate@anthropic.com'),
                            ('A Teammate', '1234+claude[bot]@users.noreply.github.com')):
            with self.subTest(f'{name} <{email}>'):
                self.assertTrue(attribution_policy.problems_with_author(name, email))

    def test_ordinary_prose_and_documentation_links_are_not_attribution(self):
        for message in ('Move claude_agents/task-simplification notes into docs/\n',
                        'Use Claude Code to regenerate TASKS.md\n',
                        'Link the message API\n\nhttps://docs.anthropic.com/en/api/messages\n',
                        'Describe the Claude Sonnet pricing table in docs/decisions.md\n',
                        'Add a note on how the task cards were drafted with Claude Code\n'):
            with self.subTest(message.strip().splitlines()[0]):
                self.assertEqual(attribution_policy.problems_with_message(message), [])

    def test_the_fixed_footers_are_all_caught(self):
        for message in (f'x\n\n{CLAUDE_TRAILER}\n',
                        'x\n\nSigned-off-by: Claude <noreply@anthropic.com>\n',
                        'x\n\nAssisted-by: Claude Code <x@example.com>\n',
                        'x\n\nGenerated with Claude Code\n',
                        'x\n\n- Generated by Claude\n',
                        'x\n\nClaude-Session-Id: 123\n',
                        'x\n\nSession-Url: https://claude.ai/chat/1\n',
                        'x\n\nhttps://claude.ai/chat/1\n',
                        'x\n\nhttps://claude.com/claude-code\n'):
            with self.subTest(message.strip().splitlines()[-1]):
                self.assertTrue(attribution_policy.problems_with_message(message))

    def test_a_human_co_author_trailer_survives_the_message_check(self):
        self.assertEqual(attribution_policy.problems_with_message(
            'Add the evaluator\n\nCo-authored-by: Teammate Two <two@example.com>\n'), [])


if __name__ == '__main__':
    unittest.main()
