"""The repository's commit-attribution policy, in one place.

Both the local `commit-msg` hook (`.githooks/commit-msg`, installed by
`tools/install_git_hooks.py`) and the CI check
(`.github/workflows/commit-attribution.yml`) call this module, so the rule a
teammate sees locally is the same rule that runs on a pull request. There is no
second copy of the checks to drift out of step - `install_git_hooks.py` copies
*this file* next to the installed hook rather than reimplementing it.

Scope: this policy is about **Claude/Anthropic credit only.**
----------------------------------------------------------------
What is rejected:

1. A commit whose **primary author** is Claude or Anthropic - the assistant
   identity itself (`Claude`, `Claude Code`, `Claude Opus 4`, `claude[bot]`,
   anything `@anthropic.com`). Agent-run commits use the configured human
   identity of the person the agent is working for.
2. A **`Co-authored-by:`/`Signed-off-by:`-style trailer** that credits that same
   Claude/Anthropic identity.
3. A **generated-with footer** such as `Generated with Claude Code`.
4. A **session footer**: a `Claude-Session:`-style trailer, a `Session:` trailer
   pointing at a Claude transcript, or a bare `claude.ai` session link alone on
   its own line.

What is explicitly **not** rejected:

* Other people. A human called *Claude Smith* or *Devin Smith* is a human; only
  the bare assistant identity is refused. Teammates always commit as
  themselves - nobody is rewritten to Ahmed.
* Other automation. `dependabot[bot]`, `github-actions[bot]` and friends are
  legitimate here; this guard is not a general bot ban.
* Other assistants. Out of scope by design, so this file never has to guess.
* Ordinary prose mentioning tooling, including the words "Claude Code" in a
  sentence, and ordinary documentation links such as `docs.anthropic.com`. The
  rule is about *credit*, not about *mentioning*.
* Real human `Co-authored-by:` trailers, which are preserved.

The committer is deliberately not checked: GitHub sets it to `GitHub
<noreply@github.com>` for web merges, which is not an authorship claim.
"""
import argparse
import re
import subprocess
import sys

#: A trailing "(Anthropic)"-style parenthetical is stripped before name matching.
_PARENTHETICAL = re.compile(r'\s*\([^)]*\)\s*$')

#: The assistant's own name, anchored whole-string. "Claude Smith" and "Claudia"
#: are people and do not match; "Claude", "Claude Code", "Claude Sonnet 4.5",
#: "claude-code[bot]" and "Anthropic" are the assistant and do.
CLAUDE_BOT_NAME = re.compile(r"""(?ix) ^ \s*
    (?:
        claude (?: [\s_-]* code )? (?: \s* \[bot\] )?
      | claude [\s_-]+ (?: ai | assistant | agent | bot )
      | claude [\s_-]+ (?: opus | sonnet | haiku | fable ) (?: [\s_-]* [\d.]+ )?
      | claude [\s_-]* [\d.]+ (?: [\s_-]* (?: opus | sonnet | haiku | fable ) )?
      | anthropic (?: [\s,]+ (?: pbc | inc\.? | llc ) )? (?: \s* \[bot\] )?
      | anthropic [\s_-]+ claude
    )
    \s* $""")

#: Anthropic-owned or Claude-bot mail addresses. Scoped so that an unrelated
#: person's address is never treated as the assistant, and so that other
#: projects' `...[bot]@users.noreply.github.com` accounts are left alone.
CLAUDE_BOT_EMAIL = re.compile(r'(?i)@anthropic\.com$'
                              r'|(?:^|\+)claude(?:[\s_-]*code)?\[bot\]@'
                              r'|(?:^|\+)anthropic\[bot\]@')

#: Trailer keys that assert authorship or credit. Their value is identity-checked,
#: so a human (or Dependabot) in one of these trailers is fine.
ATTRIBUTION_TRAILER = re.compile(
    r'(?mi)^[ \t]*(co-authored-by|co-developed-by|authored-by|assisted-by'
    r'|signed-off-by|generated-by|generated-with|created-by)[ \t]*:[ \t]*(.+?)[ \t]*$')

#: "Generated with Claude Code", with or without the robot emoji, at line start.
#: Prose keeps working because a sentence rarely opens with "Generated with".
GENERATED_FOOTER = re.compile(
    r'(?mi)^[ \t]*\W{0,4}[ \t]*(?:co-)?(?:generated|written|authored)[ \t]+'
    r'(?:with|by)\b[^\n]*?(claude|anthropic)')

#: A `Claude-Session:`-style trailer: a trailer key owned by the assistant.
VENDOR_TRAILER = re.compile(r'(?mi)^[ \t]*((?:claude|anthropic)[\w.-]*)[ \t]*:[ \t]*(.+?)[ \t]*$')

#: `Session:`/`Session-Url:` pointing at a Claude transcript.
SESSION_TRAILER = re.compile(r'(?mi)^[ \t]*(session[\w.-]*)[ \t]*:[ \t]*'
                             r'(\S*(?:claude\.ai|claude\.com|anthropic\.com)\S*)[ \t]*$')

#: A bare session link alone on a line - the shape of a session-url footer.
#: Deliberately narrow: `claude.ai` and the `claude.com/claude-code` product
#: path only, so an ordinary `docs.anthropic.com` reference is not attribution.
SESSION_URL_LINE = re.compile(
    r'(?mi)^[ \t]*<?(https?://(?:www\.)?(?:claude\.ai/\S*'
    r'|claude\.com/(?:claude-code|chat|session)\S*))>?[ \t]*\.?[ \t]*$')


def parse_ident(ident):
    """Split a Git ident (``Name <email> 1700000000 +0500``) into (name, email)."""
    found = re.match(r'^(.*?)[ \t]*<([^>]*)>', ident.strip())
    if not found:
        return ident.strip(), ''
    return found.group(1).strip(), found.group(2).strip()


def is_claude_identity(name, email):
    """True only for the Claude/Anthropic assistant itself, not for people."""
    bare = _PARENTHETICAL.sub('', (name or '').strip())
    return bool(CLAUDE_BOT_NAME.match(bare) or CLAUDE_BOT_EMAIL.search(email or ''))


def problems_with_author(name, email):
    """Reject Claude/Anthropic as the primary author. Everyone else passes."""
    if is_claude_identity(name, email):
        return [f'the primary author {name!r} <{email}> is the Claude/Anthropic assistant; '
                'commit as the human whose work this is, using their configured Git identity']
    return []


def problems_with_message(message):
    """Reject Claude/Anthropic credit in trailers and footers; keep human credit."""
    message = message or ''
    problems = []
    for key, value in ATTRIBUTION_TRAILER.findall(message):
        if is_claude_identity(*parse_ident(value)):
            problems.append(f'{key}: trailer credits Claude/Anthropic ({value!r}); remove it '
                            '- real human co-authors and other automation are fine')
    for match in GENERATED_FOOTER.finditer(message):
        problems.append(f'generated-with footer {match.group(0).strip()!r}; '
                        'describe the tooling in prose instead of crediting it')
    for key, value in VENDOR_TRAILER.findall(message):
        problems.append(f'{key}: trailer is a Claude/Anthropic footer ({value!r}); remove it')
    for key, value in SESSION_TRAILER.findall(message):
        problems.append(f'{key}: trailer links a Claude session ({value!r}); remove it')
    for url in SESSION_URL_LINE.findall(message):
        problems.append(f'session link {url!r} stands alone as a footer; remove it')
    return problems


def check(name, email, message):
    """Every policy problem with one commit, as a list of human-readable lines."""
    return problems_with_author(name, email) + problems_with_message(message)


def report(problems, *, subject='This commit', stream=sys.stderr):
    """Print a refusal a teammate can act on. Returns the process exit status."""
    if not problems:
        return 0
    print(f'{subject} breaks the commit-attribution policy:', file=stream)
    for problem in problems:
        print(f'  - {problem}', file=stream)
    print('Policy: tools/attribution_policy.py (same rule locally and in CI).', file=stream)
    return 1


def _git(args, cwd=None):
    done = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def check_range(commit_range, cwd=None):
    """Check only the commits a range introduces, oldest-first.

    CI passes ``<base>..<head>``, so pre-existing history on the base branch -
    including the legacy Claude co-author trailers already in ``main`` - is
    outside the range and is not re-litigated. Returns [(sha, [problems])].
    """
    shas = _git(['rev-list', '--reverse', commit_range], cwd=cwd).split()
    results = []
    for sha in shas:
        ident = _git(['show', '-s', '--format=%an%n%ae', sha], cwd=cwd).splitlines()
        name, email = (ident + ['', ''])[:2]
        message = _git(['show', '-s', '--format=%B', sha], cwd=cwd)
        results.append((sha, check(name, email, message)))
    return results


def _author_from_git(cwd=None):
    """The identity this commit will actually record, env overrides included."""
    return parse_ident(_git(['var', 'GIT_AUTHOR_IDENT'], cwd=cwd))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--message-file', help='commit-msg hook mode: check this draft message')
    group.add_argument('--range', dest='commit_range', metavar='BASE..HEAD',
                       help='CI mode: check only the commits this range introduces')
    parser.add_argument('--repo', default=None, help='run git in this directory')
    args = parser.parse_args(argv)

    if args.message_file:
        with open(args.message_file, encoding='utf-8', errors='replace') as handle:
            message = handle.read()
        name, email = _author_from_git(args.repo)
        return report(check(name, email, message), subject=f'{name} <{email}>:')

    failures = 0
    checked = check_range(args.commit_range, args.repo)
    for sha, problems in checked:
        failures += report(problems, subject=f'Commit {sha[:12]}')
    print(f'Checked {len(checked)} new commit(s) in {args.commit_range}; '
          f'{failures} rejected.')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
