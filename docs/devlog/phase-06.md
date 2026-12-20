# Phase 06 — memory and file tools · `v0.6.0`

**Dates:** 2026-12-19 → 2026-12-20 · **PRs:** #56, #58, #59, #60, #61

## Built

- Added a memory structure for the agent.
- The general AGENTS.md, effective for all sessions, is stored in ~/.swe-agent/AGENTS.md
- For project-wide memory, projects are isolated from one another
- File tools that support `edit` and `write`

## Issues and fixes

- File tools run outside the sandbox so it has its own file check.
- Symlinks are rejected cuz TOCTOU race.

## Next

- Phase07: MCP and Skills.
