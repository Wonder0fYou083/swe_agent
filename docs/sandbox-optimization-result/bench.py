"""Latency of one scripted agent task on the host, in Docker and under Seatbelt.

Run from the repo root (uv puts .venv/bin first on PATH, so `python3 -m pytest` works under
Seatbelt, which passes the host's PATH):

    uv run python docs/sandbox-optimization-result/bench.py

No model is called. ScriptedModel replays the same eight tool calls through the real Agent
loop, so the only thing that differs between runs is `run_command`. It costs no API money.
"""

import functools
import json
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from swe_agent.cli.main import agent_home
from swe_agent.core.agent import Agent
from swe_agent.models.fake import ScriptedModel, bash_call, text_reply
from swe_agent.telemetry.trace import StepRecord
from swe_agent.tools.bash import (
    DENY_READ_IN_HOME,
    SANDBOX_IMAGE,
    BashResult,
    run_bash,
    run_bash_in_sandbox,
    run_bash_in_seatbelt,
)

RunCommand = Callable[[str, Path], BashResult]


@dataclass
class Run:
    runner: str
    wall_ms: float
    command_ms: list[float]
    round: int = 0


HERE = Path(__file__).resolve().parent
TOY_REPO = HERE.parents[1] / "tests" / "fixtures" / "toy_repo"
RESULTS = HERE / "results.json"
ROUNDS = 15  # measured rounds; one warm-up round before them is discarded

FIXED_MEDIAN = '''"""Small statistics helpers."""


def mean(values: list[float]) -> float:
    """Return the arithmetic mean of `values`."""
    if not values:
        raise ValueError("mean of an empty list")
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    """Return the median of `values`."""
    if not values:
        raise ValueError("median of an empty list")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 0:
        return (ordered[middle - 1] + ordered[middle]) / 2
    return ordered[middle]
'''

# Fix the even-length median bug in the toy repo, the way an agent would: look, run the
# tests, find the line, rewrite the file, run the tests again, check the answer.
# Only commands that behave the same on macOS and in the Linux image: no git (not in
# the image) and no `sed -i` (BSD and GNU differ).
TASK = [
    "ls",
    "cat README.md",
    "cat stats.py",
    "python3 -m pytest -q",
    "grep -n middle stats.py",
    f"cat > stats.py <<'EOF'\n{FIXED_MEDIAN}EOF",
    "python3 -m pytest -q",
    'python3 -c "from stats import median; print(median([4, 1, 3, 2]))"',
]
# The first test run fails (1 test), everything else succeeds. Any other pattern means a
# runner did something different, and its timings would not be comparable.
EXPECTED_EXIT_CODES = [0, 0, 0, 1, 0, 0, 0, 0]


def deny_list() -> list[Path]:
    """The deny list the CLI builds for Seatbelt."""
    return [Path.home() / name for name in DENY_READ_IN_HOME] + [agent_home() / "env"]


def runner(name: str, session_tmp: Path) -> RunCommand:
    if name == "host":
        return run_bash
    if name == "docker":
        return run_bash_in_sandbox
    return functools.partial(run_bash_in_seatbelt, tmp_dir=session_tmp, deny_read=deny_list())


def fresh_workspace(parent: Path) -> Path:
    workspace = parent / "toy_repo"
    shutil.copytree(TOY_REPO, workspace, ignore=shutil.ignore_patterns("__pycache__", ".*"))
    return workspace.resolve()


def run_task(name: str) -> Run:
    """One agent run of TASK with `name`'s runner, in a fresh copy of the toy repo."""
    with tempfile.TemporaryDirectory() as parent, tempfile.TemporaryDirectory() as session_tmp:
        workspace = fresh_workspace(Path(parent))
        model = ScriptedModel([*(bash_call(c) for c in TASK), text_reply("done")])
        steps: list[StepRecord] = []
        agent = Agent(
            model,
            cwd=workspace,
            system_prompt="bench",
            run_command=runner(name, Path(session_tmp).resolve()),
            on_step=steps.append,
        )
        t0 = time.monotonic_ns()
        result = agent.run("fix the median of an even-length list")
        wall_ms = (time.monotonic_ns() - t0) / 1e6

    tools = [t for step in steps for t in step.tools]
    exit_codes = [t.exit_code for t in tools]
    if result.stop != "submitted" or exit_codes != EXPECTED_EXIT_CODES:
        outputs = "\n---\n".join(t.observation for t in tools)
        raise SystemExit(f"{name}: stop={result.stop}, exit codes {exit_codes}\n{outputs}")
    return Run(name, wall_ms, [(t.ended_ns - t.started_ns) / 1e6 for t in tools])


def preflight(name: str) -> str:
    """Which python3 and pytest each runner sees. Not timed, not part of the task."""
    with tempfile.TemporaryDirectory() as parent, tempfile.TemporaryDirectory() as session_tmp:
        workspace = fresh_workspace(Path(parent))
        run = runner(name, Path(session_tmp).resolve())
        out = run("command -v python3; python3 -m pytest --version", workspace).output
    return out.replace(str(Path.home()), "~").strip()


def summary(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "p90": statistics.quantiles(values, n=10)[8],
        "min": min(values),
        "max": max(values),
    }


def machine() -> dict[str, str]:
    def out(*argv: str) -> str:
        return subprocess.run(argv, capture_output=True, text=True).stdout.strip()

    return {
        "macos": platform.mac_ver()[0],
        "cpu": out("sysctl", "-n", "machdep.cpu.brand_string"),
        "cores": out("sysctl", "-n", "hw.ncpu"),
        "docker_server": out("docker", "version", "--format", "{{.Server.Version}}"),
        "sandbox_image_bytes": out(
            "docker", "image", "inspect", SANDBOX_IMAGE, "--format", "{{.Size}}"
        ),
    }


def main() -> None:
    names = ["host", "docker", "seatbelt"]
    checks = {name: preflight(name) for name in names}
    for name, text in checks.items():
        print(f"[{name}] {text.replace(chr(10), ' | ')}")

    for name in names:  # warm-up, discarded: an idle Docker VM starts slower
        run_task(name)

    runs: list[Run] = []
    for r in range(ROUNDS):
        order = names[r % 3 :] + names[: r % 3]  # rotate, so no runner always goes first
        for name in order:
            run = run_task(name)
            run.round = r + 1
            runs.append(run)

    stats: dict[str, object] = {}
    for name in names:
        mine = [run for run in runs if run.runner == name]
        walls = [run.wall_ms for run in mine]
        per_command = [[run.command_ms[i] for run in mine] for i in range(len(TASK))]
        stats[name] = {
            "task_wall_ms": summary(walls),
            "per_command_ms": [summary(column) for column in per_command],
            "all_commands_ms": summary([x for column in per_command for x in column]),
        }

    RESULTS.write_text(
        json.dumps(
            {
                "machine": machine(),
                "rounds": ROUNDS,
                "task": TASK,
                "expected_exit_codes": EXPECTED_EXIT_CODES,
                "preflight": checks,
                "stats": stats,
                "runs": [asdict(run) for run in runs],
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
