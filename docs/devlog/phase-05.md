# Phase 05 — title · `v0.5.0`

**Dates:** 2026-12-05 → 2026-12-05 · **PRs:** #49, #50, #51, #52

## Built

- Added human-in-the-loop.
- Designed functions that use regular expression to detect risky commands.
- For risk commands, ask for approval first. If denied, during the agent loop, the tool-calls loop will break
- Optimized sandbox: use macOS's built in sandbox Seatbelt instead of docker
- One session one sandbox, instead of each command
- About 3× faster on this task, and about 11× less time spent in the sandbox per command

## Issues and fixes

- For seatbelt profile, deny default instead of allow default

## Next

- Multiagent system
