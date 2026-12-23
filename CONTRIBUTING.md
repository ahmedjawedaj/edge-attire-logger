# Contributing to EdgeLog

Thanks for helping. This project is measured, not guessed: a change is good when a number moves in the right
direction on the right platform, and the evidence is written down.

## Set up

```bash
git clone https://github.com/ahmedjawedaj/edge-attire-logger.git && cd edge-attire-logger
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-host.txt ruff==0.9.10
python tools/install_git_hooks.py        # commit-msg guard, once per clone
python -m unittest discover -s tests     # about two minutes, no weights needed
ruff check .
```

You do not need a Raspberry Pi, a camera or model weights to work on most of the code. Anything that needs
them is marked and skipped by the tests.

## Workflow

1. Open an issue first for anything bigger than a small fix. Use the feature template and say which metric
   should move.
2. Branch from `main`: `feat/short-name`, `fix/short-name` or `docs/short-name`.
3. Keep a pull request to one idea. Add or update tests with the change.
4. Open a pull request. Fill in the template. CI must be green and one maintainer review is required.
5. Pull requests are squash or merge committed. `main` is protected and never force-pushed.

## Commit messages

Imperative, present tense, a short subject (about 70 characters) and a body that says why. Example:

```
Mask lower-colour loss when the crop hides the legs

Cropped training images kept the lower label, which taught the model to
answer "not visible". The loss is now masked per field.
```

Commit as yourself. The `commit-attribution` check rejects commits that credit an AI assistant as author or
co-author (policy in `tools/attribution_policy.py`, local hook via `python tools/install_git_hooks.py`). Using an
assistant to write code is fine, you stay responsible for it.

## Standards for changes

- **Tests.** New behaviour needs a test. Tests must run without a Pi, camera or weights.
- **Experiments.** A change that claims a speed or accuracy gain adds an entry to `experiments/ledger.json`
  with the parent version, the full metric change and a keep or discard decision.
  Validate with `python run.py validate-ledger`.
- **Frozen files.** `configs/b0_teacher.yaml`, its prompt, and `manifests/` are hash-pinned. Do not edit them to
  make a check pass. A hash mismatch is a real result.
- **Latency claims** come from a Raspberry Pi 5 run, measured end to end. Host runs are diagnostics.
- **Accuracy claims** state the number of distinct people or outfits and an interval. Do not tune thresholds on
  test people.
- **Data.** Never commit images of people, videos, model weights or dataset files. See
  [docs/DATASETS.md](docs/DATASETS.md).
- **Style.** Plain Python 3.11 or newer, type hints where they help, short functions. `ruff check .` must pass.
- **Docs.** If behaviour or a published number changes, update the README and `docs/` in the same pull request.

## Reviewing

Reviewers check that the claim matches the evidence, that tests would fail without the change, and that no
frozen file or data file slipped in. Disagreement is fine, say why and propose the measurement that settles it.

## Reporting problems

Bugs and proposals go to GitHub issues. Security problems go through the private process in
[SECURITY.md](SECURITY.md).
