# swe_agent

A SWE agent built from scratch, with no agent framework.

> Not affiliated with Princeton's [SWE-agent](https://github.com/SWE-agent/SWE-agent).

![swe_agent's structure](docs/architecture.svg)

## What I built

### Sandbox

I optimized sandbox mechanisms. It's now about 3× faster on a task, and about 11× less time spent in the sandbox per command. Here's the report [Sandbox optimization result](docs/sandbox-optimization-result/report.md). How I did it: Instead of a brand new docker container for every single command, where there's nothing (like g++/gcc) other than the files under current directory, I used macOS's Seatbelt instead. For the seatbelt profile I used "deny default" first and add allowed rules one by one later. The reason for that is macOS's kernal mechanisms (mach-messgae calls background services outside the sandbox).

I added a docker container for each bash command run: a fresh Docker container with no network, CPU, memory, process and time limits, and only the repository writable. Tests show that escape attempts fail cleanly: writing outside the workspace, reaching the network, a fork bomb, using too much memory, reading host secrets.

### Human in the loop

I added human-in-the-loop function to my agent, just like what claude code does.
For risky commands, like ones that write files, ask for user's approval first.
Regular expression is used to detect commands that are risky

### Memory

Memory follows Claude Code's design: plain Markdown files that the agent reads at session start and writes with its own tools.

![swe_agent's memory structure](docs/devlog/memory-structure.svg)

At session start, the system prompt gets, in this order:

1. `~/.swe-agent/AGENTS.md`: the general AGENTS.md, effective for all sessions.
2. Every `AGENTS.md` from the top folder down to the start folder, so a subfolder's file loads after the repo root's.
3. The project's memory index, `~/.swe-agent/projects/<slug>/memory/MEMORY.md`: its first 200 lines or 25,000 bytes, quoted with `> `.

Projects are isolated from one another: each git repo gets its own memory folder, shared by its worktrees and subfolders. Only the index is loaded, and the agent reads a memory file with `cat` when it needs one. To save a memory, the agent writes one Markdown file and adds a line for it to `MEMORY.md`, using the `write` and `edit` tools. `--no-memory` turns all of it off.

`write` and `edit` run in swe_agent's own process, outside the sandbox, so they have their own path check. Only the repo and the memory folder are writable, the secrets that Seatbelt hides (such as the API key in `~/.swe-agent/env`) stay off limits, and symlinks are refused. A memory write never asks. On the host, a repo write shows its diff and asks first. Under `--docker`, `bash` is the only tool.

### Evaluation

I ran a harness evaluation on my agent by letting claude create 10 tests and record the results.
[Evaluation results](evals/results); [Evaluation tasks](evals/tasks), and live tests can be run with

```bash
python3 evals/run.py
```

### Sessions and context

I enabled multiple user-agent turns in one session. For each turn,
all previous turns' chat histories are in the context. There's also a context manager in each step,
indicating how full is the context window so far. A warning will be raised if context window is 90% full.

I added an interactive GUI. Check it out by running

```bash
swe-agent
```

from the project folder you wanna work in.

### Models and streaming

I added an OpenAi adapter so that my agent
now supports other models (gpt-6-luna). I also added streaming (`sse.py`) which records TTFT of each step which can be
tracked in the session's log.

### MVP and live run

A MVP swe agent is finished. I first built a bash tool from scratch,
which uses python subprocess to run bash command. It starts a new session every time (`start_new_session=True`).
I built a logger to record each session from start to end, which also
includes every step, it's type (tool_call, text, etc), and it's token cost. I built raw http request from scratch
utilizing python httpx.
I unite the message (from and to the Anthropic API) format to my customized types for the agent to read.
I asked claude to build the cli and then I conducted a live run: the agent is asked to fix a small bug in a toy repo.
There're two runs: cache and no cache. Each run's log is in docs/live-run.

## Quickstart

Requires Python 3.12+. Install the `swe-agent` command with [pipx](https://pipx.pypa.io/) (or plain `pip`):

```bash
pipx install git+https://github.com/Wonder0fYou083/swe_agent.git
```

Commands run on your machine, and the agent asks before any command that isn't read-only. To run them in a Docker container with `--docker` instead, you also need [Docker](https://docs.docker.com/get-docker/) running, and the sandbox image built once. The build needs the network; the containers it makes have none:

```bash
curl -fsSL https://raw.githubusercontent.com/Wonder0fYou083/swe_agent/main/docker/sandbox.Dockerfile | docker build -t swe-agent-sandbox -
```

Put your key in `~/.swe-agent/env` as `ANTHROPIC_API_KEY=...`, then run it from any folder:

```bash
swe-agent run "make the tests pass"    # works on the current folder
```

`--yes` runs every command without asking. `--sandbox` runs the commands under macOS Seatbelt: no network, and only that folder (or the one given with `--cwd`) and a temporary folder are writable. `--docker` runs each one in a fresh container, where only that folder is visible and writable.

To work on the code, clone the repo and use [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run swe-agent --version
uv tool install --editable .    # optional: puts your clone's swe-agent on PATH
docker build -t swe-agent-sandbox -f docker/sandbox.Dockerfile docker/    # the image for --docker
```

To use an OpenAI model instead, put `OPENAI_API_KEY=...` in the same file. Any other server that speaks the same Chat Completions format works with `--base-url`:

```bash
swe-agent run "make the tests pass" --provider openai --model gpt-6-luna --reasoning-effort none
```

Each run's log is written to `~/.swe-agent/runs/<session_id>.jsonl`. Add `--stream` (Anthropic only) to stream responses, which records each step's TTFT as `model_first_token_ns`.

## Development

```bash
uv run pre-commit install    # once: run ruff and gitleaks on every commit
uv run pytest                # tests
uv run ruff check . && uv run ruff format --check .
uv run pyright               # types
```

CI runs the same lint, type and test commands on every pull request.

## Project docs

- [AGENTS.md](AGENTS.md): instructions for coding agents working on this repo
- [docs/devlog/](docs/devlog/): what was built in each phase
- [docs/live-run/](docs/live-run/): one real run, start to finish, with its traces

## License

[MIT](LICENSE)
