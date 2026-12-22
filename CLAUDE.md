# Project instructions

@AGENTS.md

The rule from that file that must never be missed: **commit as the configured
human Git identity, and add no Claude/Anthropic attribution** - no
`Co-authored-by:` naming Claude or Anthropic, no `Generated with Claude Code`
footer, no session-URL or `Claude-Session:` trailer. Real human co-authors stay,
and an agent working for a teammate commits as that teammate. Install the guard
once per clone with `python tools/install_git_hooks.py`, and do not use
`git commit --no-verify` here.
