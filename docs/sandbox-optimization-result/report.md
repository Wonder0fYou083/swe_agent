# Sandbox latency: host, Docker and Seatbelt on the same task

One agent task, run 15 times with each of the three `run_command` choices. Under Seatbelt the whole task took **375 ms**, against **1,177 ms** in Docker and **299 ms** on the host with no sandbox (medians). Seatbelt adds about **5–16 ms per command**, where Docker adds about **100–120 ms**.

Measured at commit `55d118b`.

## The task

The toy repo in `tests/fixtures/toy_repo` has a bug: `median` returns the upper middle value for an even-length list, so one of its five tests fails. The task fixes it in eight `bash` calls, the way an agent would:

| # | Command | Exit code |
| --- | --- | --- |
| 1 | `ls` | 0 |
| 2 | `cat README.md` | 0 |
| 3 | `cat stats.py` | 0 |
| 4 | `python3 -m pytest -q` | 1 (1 failed, 4 passed) |
| 5 | `grep -n middle stats.py` | 0 |
| 6 | `cat > stats.py <<'EOF' … EOF` (rewrites the file with the fix) | 0 |
| 7 | `python3 -m pytest -q` | 0 (5 passed) |
| 8 | `python3 -c "from stats import median; print(median([4, 1, 3, 2]))"` | 0 (prints `2.5`) |

Every command behaves the same on macOS and in the Linux image. There's no `git` (it isn't in the image) and no `sed -i` (BSD and GNU differ).

## Method

- **The same agent loop for every runner.** `ScriptedModel` replays the eight tool calls through the real `Agent`, and only `run_command` changes:
  - **host:** `run_bash`;
  - **Docker:** `run_bash_in_sandbox`, a fresh container per command;
  - **Seatbelt:** `run_bash_in_seatbelt`, with the deny list the CLI builds and a fresh session temp folder per run.

  All three are the merged code, unchanged.
- **No model is called**, so the numbers isolate the sandbox, and the run costs no API money.
- **Same work, checked:** every run must end with stop `submitted` and the exit codes in the table above, or the benchmark aborts. A runner that failed fast (pytest missing, a denied write, a mount problem) would otherwise look fast.
- **Preflight**, not timed: all three found `pytest 9.1.1`. The host and Seatbelt use the project's `.venv/bin/python3`, because `uv run` puts it first on `PATH` and Seatbelt passes the host's `PATH`. Docker uses the image's `/usr/local/bin/python3`.
- **Fresh workspace:** each run gets a new copy of the toy repo, at its resolved path.
- **Rounds:** one warm-up run per runner, discarded, then 15 rounds. The order of the runners rotates each round, so no runner always goes first.
- **Timings:**
  - per command: `ToolRecord.ended_ns - started_ns`, collected through `on_step`;
  - per task: wall time around `agent.run`.

**Machine:** macOS 15.6.1, Apple M3, 8 cores. Docker server 29.9.2, `swe-agent-sandbox` image 235 MB.

## Results

### Whole task (n = 15 per runner)

| Runner | Median | p90 | Min | Max | Added to the host's median |
| --- | --- | --- | --- | --- | --- |
| host | 299 ms | 336 ms | 291 ms | 346 ms | — |
| Seatbelt | 375 ms | 396 ms | 349 ms | 398 ms | +77 ms (1.26×) |
| Docker | 1,177 ms | 1,239 ms | 1,141 ms | 1,256 ms | +878 ms (3.94×) |

For this task, Seatbelt adds about 11 times less time than Docker.

### Per command (median of 15, ms)

| # | Command | host | Seatbelt | Docker | Seatbelt − host | Docker − host |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `ls` | 3.0 | 17.4 | 125.8 | +14.4 | +122.9 |
| 2 | `cat README.md` | 2.4 | 10.6 | 110.0 | +8.1 | +107.5 |
| 3 | `cat stats.py` | 2.4 | 9.5 | 104.7 | +7.0 | +102.2 |
| 4 | `python3 -m pytest -q` | 139.5 | 155.4 | 241.6 | +15.9 | +102.0 |
| 5 | `grep -n middle stats.py` | 3.3 | 9.2 | 115.2 | +5.9 | +111.9 |
| 6 | `cat > stats.py <<'EOF' …` | 2.9 | 8.6 | 113.7 | +5.7 | +110.8 |
| 7 | `python3 -m pytest -q` | 128.9 | 137.3 | 236.1 | +8.4 | +107.2 |
| 8 | `python3 -c "…median…"` | 13.8 | 19.3 | 119.0 | +5.5 | +105.2 |

Across all 120 commands per runner, the median command took 3.7 ms on the host, 11.9 ms under Seatbelt and 118.9 ms in Docker.

## What the numbers say

- **Docker's cost is per command, not per unit of work.** Every command pays about 100–120 ms to start a container. `cat` and `pytest` both pay it, so it dominates short commands: `cat README.md` was 46 times slower than on the host.
- **Seatbelt's cost is a few milliseconds per command:** starting through `sandbox-exec`, which applies the profile before it runs bash. The overhead stays under 16 ms even for `pytest`.
- **The work itself runs at host speed under Seatbelt.** The two `pytest` runs took 155 and 137 ms under Seatbelt, against 140 and 129 ms on the host. In Docker the same runs took about 240 ms.
- **For a real session it adds up.** An agent session runs tens of commands. At 30 commands, Docker adds about 3.3 s of sandbox time and Seatbelt about 0.3 s. Model calls usually take seconds each, so the model still dominates a real session's wall time.

## Limits of this measurement

- **No `git` or compiler.** Under Seatbelt, Xcode's `/usr/bin` shims (`git`, `g++`) print an xcrun cache error and run slower, because `HOME` is the session temp folder: about +56 ms for `git` and +100 ms for `g++`, measured separately for PR 2. This task can't show that, because the image has no `git`.
- **Different resource limits.** The Docker runner sets `--cpus 1 --memory 1g`; Seatbelt has no limits. `pytest` on a 41-line repo barely uses the CPU, but a heavier test suite could widen the gap for reasons other than container start-up.
- **One machine and a small repo.** Docker Desktop runs containers in a Linux VM, and its start-up time depends on the VM's state. The warm-up run hides the cold-VM case, so the first command after the VM has been idle can be slower than shown here.
- **Docker stays as `--docker`.** `run` and `chat` now run commands on the host by default; `--sandbox` is Seatbelt and `--docker` is the container measured here. `bench.py` calls the runners directly, so it doesn't depend on those flags.

## Reproduce

From the repo root, with Docker running and the sandbox image built:

```bash
uv run python docs/sandbox-optimization-result/bench.py
```

It takes about 30 s. It prints the summary and rewrites `results.json`.

## Files

- `bench.py`: the task, the runners and the checks.
- `results.json`: machine facts, the preflight output, summaries, and every run's per-command timings.
