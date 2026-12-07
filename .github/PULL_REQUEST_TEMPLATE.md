## Behavior

What changed for someone running constare.

## Issue

Link the issue, or say there is none.

## Checks

- [ ] `.venv/bin/ruff check .`
- [ ] `.venv/bin/mypy --strict constare`
- [ ] `.venv/bin/python -m pytest -m "not agent"` (or relevant unit tests on macOS/Windows; Linux CI runs the full suite)
- [ ] Added a one-sentence entry under `## Unreleased` in `CHANGELOG.md` (required for user-visible changes; never edit released versions)

## Test

The test you added or updated in `tests/`. If this change has no behavior to test, say so.

## Bug fix

If this fixes a bug, name the command and paste the output from before the change. Delete home directory paths, the agent binary path, secrets, and anything from a real network.

## AI usage
<!-- Keep the checkboxes below intact; CI checks them automatically. -->

- [ ] No AI tool was used for this pull request.
- [ ] An AI tool helped draft this pull request.
  - **Model / tool**: <!-- e.g. Claude / Codex / Grok / Gemini -->
  - **Effort / mode**: <!-- e.g. low / medium / high / xhigh, or N/A -->
  - [ ] I understand every line of this diff, verified the code is valid, and added or updated valid tests (not generated rubber-stamp assertions).

## Explanation

If an AI tool drafted any part of this patch, explain what the code does, which files you changed, and why the test failed before the change and passes after it. A patch you cannot explain will be closed.
