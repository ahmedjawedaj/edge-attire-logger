# Instructions for coding agents

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and
[README.md](README.md) for the project. This file covers one thing only:
**who a commit is attributed to.**

## Attribution rules

1. Commit with the configured **human** Git identity. An agent is never the
   primary author, and an agent working for a teammate commits as *that
   teammate* - not as the maintainer, and not as itself. Teammates stay themselves;
   nobody is rewritten.
2. Do **not** add any of these to a commit message, a PR title or a PR body:
   - `Co-authored-by:` / `Signed-off-by:` / `Assisted-by:` naming Claude or
     Anthropic
   - `Generated with Claude Code`, or any generated-with/written-by footer
   - a `Claude-Session:`-style trailer, or a bare `claude.ai` session link
3. **Preserve real human co-authors.** If a commit genuinely has two human
   authors, keep the `Co-authored-by:` trailer for the second one.
4. Describing the tooling in ordinary prose is fine - "regenerated with
   `scripts/video_run.py`", a sentence that mentions Claude Code, or a link to
   `docs.anthropic.com`. The rule is about *credit*, not about *mentioning*.
5. Do not change `user.name`/`user.email`, and do not bypass the hook with
   `git commit --no-verify`. A commit that needs an exception needs a
   conversation first.

Scope: this is a **Claude/Anthropic attribution** rule, not a bot ban. A human
called Claude Smith is a human, and `dependabot[bot]` or
`github-actions[bot]` are legitimate authors here.

## The guard

One policy module, [`tools/attribution_policy.py`](tools/attribution_policy.py),
is enforced in two places, so local and CI results always agree:

```bash
python tools/install_git_hooks.py           # install the commit-msg hook (once per clone)
python tools/install_git_hooks.py --check    # is it installed and current?
python tools/install_git_hooks.py --repo ../other-clone   # install elsewhere
```

The installer copies two files into the Git-resolved hooks directory: the
wrapper and a byte-exact copy of the policy module. That second copy is what
lets `--repo` protect an unrelated or older checkout, which does not contain
`tools/attribution_policy.py`, without copying any application source into it.
It refuses to overwrite a hook or policy file it did not write, and it refuses
to install at all when `core.hooksPath` is configured - Git would run hooks from
there, so a copy into `.git/hooks` would never execute. It never changes your
Git configuration.

[`.github/workflows/commit-attribution.yml`](.github/workflows/commit-attribution.yml)
runs the same module over `base..head` on every pull request, so it judges only
the commits that pull request adds.

Tests: `python -m unittest tests.test_commit_attribution`.
