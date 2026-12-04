## What changes

<!-- Short summary. One PR, one topic. -->

## Why

<!-- Problem or reason. Link the issue if there is one (Closes #N). -->

## How it was tested

<!-- Commands you ran and the result. For retrieval or evaluation changes, attach
the JSON from benchmarks/results/ or the before and after metrics. -->

## Checklist

- [ ] `uv run pytest` passes
- [ ] `uv run ruff format --check .` and `uv run ruff check .` pass
- [ ] `uv run pyright` passes
- [ ] No secrets: no `.env`, no keys, no DSN with a password
- [ ] No spending: tests do not call paid APIs or the network (`httpx.MockTransport`)
- [ ] Every new paid adapter calls `require_spend` before the HTTP call
- [ ] Honest `source`: `local:<x>`, `ollama:<model>`, `synthetic` or `live:<provider>:<model>`
- [ ] No estimated number is presented as measured (what did not run stays `pending`)
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] PR targets the right branch (`develop`, or `main` only for `hotfix/*`)
