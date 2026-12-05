"""Phase 5, PR 1: ask before running a command. Copy to tests/test_approvals.py.

Every test runs on ScriptedModel and the host `bash`: no network, no API key, no sandbox.
Commands run in pytest's tmp_path, so `touch` only ever creates files there.
"""

import time
from collections.abc import Callable
from pathlib import Path

import pytest

from swe_agent.core.agent import Agent
from swe_agent.models.fake import ScriptedModel, bash_call, text_reply
from swe_agent.models.types import TextBlock, ToolResult
from swe_agent.telemetry.logger import read_trajectory
from swe_agent.telemetry.trace import SessionEnd, StepRecord, ToolRecord, TurnEnd
from swe_agent.tools.approvals import Approver, Decision, is_read_only

# --- is_read_only -------------------------------------------------------------------------

RUN_WITHOUT_ASKING = [
    "ls",
    "ls -la src",
    "cat README.md",
    "cat 'my notes.txt'",
    "head -n 20 src/app.py",
    "tail -5 build.log",
    "wc -l src/a.py src/b.py",
    "grep -rn 'def main' src",
    "grep --include=*.py -rn TODO .",
    "pwd",
    "which python3",
    "stat setup.py",
    "git status",
    "git diff",
    "git diff HEAD~1 -- src",
    "git log --oneline -5",
    "git log HEAD..main",
    "git show HEAD:README.md",
]

ASK_FIRST = [
    "",  # nothing to run
    "rm -rf build",  # not on the list
    "python3 -m pytest",  # runs code
    "echo hi",  # not on the list
    "sed -n 1p x.py",  # sed -i writes
    "cat x > y",  # redirect
    "ls; rm x",  # a second command
    "ls && rm x",
    "ls || rm x",
    "ls | sh",  # pipe
    "ls &",  # background
    "ls\nrm x",  # newline
    "cat $(echo x)",  # command substitution
    "cat `echo x`",
    "cat $HOME/.netrc",  # expansion
    "cat <(ls)",  # process substitution
    "cat {/etc/passwd,README.md}",  # brace expansion
    "cat 'unbalanced",  # shlex can't split it
    "cat ~/.ssh/id_rsa",  # outside the repo
    "cat /etc/passwd",
    "grep -r x ../..",
    "head src/../../secret",
    "grep -f/etc/passwd x",  # an option's value is a path too
    "grep --file=/etc/passwd x",
    "cat .env",  # API keys
    "cat config/.env.local",
    "git -c core.pager=sh log",  # git options before the subcommand
    "git push",
    "git checkout main",
    "git log --output=out.txt",  # writes a file
    "git diff --ext-diff",  # runs a configured program
    "find . -delete",
    "rg --pre sh x",
    "tree -o out.txt",
    "file -C -m magic",
]


@pytest.mark.parametrize("command", RUN_WITHOUT_ASKING)
def test_read_only_commands_run_without_asking(command: str) -> None:
    assert is_read_only(command)


@pytest.mark.parametrize("command", ASK_FIRST)
def test_anything_else_asks_first(command: str) -> None:
    assert not is_read_only(command)


# --- the agent ----------------------------------------------------------------------------


class FakeApprover:
    """Answers from a script, in order, and records every command it was asked about."""

    def __init__(self, *answers: Decision) -> None:
        self._answers = list(answers)
        self.asked: list[str] = []

    def __call__(self, command: str) -> Decision:
        self.asked.append(command)
        assert self._answers, f"asked about {command!r}, but the script has no answer left"
        return self._answers.pop(0)


YES = Decision(approved=True)
NO = Decision(approved=False)


def _agent(
    model: ScriptedModel,
    cwd: Path,
    *,
    approve: Approver | None,
    clock: Callable[[], int] = time.monotonic_ns,
) -> Agent:
    return Agent(
        model,
        cwd=cwd,
        system_prompt="sys",
        trajectory_dir=cwd / "runs",
        clock=clock,
        approve=approve,
    )


def _steps(path: Path | None) -> list[StepRecord]:
    assert path is not None
    return [r for r in read_trajectory(path) if isinstance(r, StepRecord)]


def test_an_approved_command_runs(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch made.txt"), text_reply("done")])
    approver = FakeApprover(YES)

    result = _agent(model, tmp_path, approve=approver).run("make a file")

    assert result.stop == "submitted"
    assert approver.asked == ["touch made.txt"]
    assert (tmp_path / "made.txt").exists()


def test_a_read_only_command_runs_without_asking(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("ls"), text_reply("done")])
    approver = FakeApprover()  # no answers: asking at all fails the test

    result = _agent(model, tmp_path, approve=approver).run("look around")

    assert result.stop == "submitted"
    assert approver.asked == []


def test_a_decline_ends_the_turn_without_running_the_command(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch made.txt"), text_reply("never requested")])
    approver = FakeApprover(Decision(approved=False, note="use make clean instead"))

    result = _agent(model, tmp_path, approve=approver).run("clean up")

    assert result.stop == "dame"
    assert result.steps == 1
    assert len(model.requests) == 1  # the model isn't called again in this turn
    assert not (tmp_path / "made.txt").exists()

    (record,) = _steps(result.trajectory)[0].tools
    assert record.approval == "dame"
    assert record.is_error
    assert "declined" in record.observation.lower()
    assert "use make clean instead" in record.observation


def test_a_decline_gives_every_later_call_in_the_step_a_result(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch a.txt", "touch b.txt")])
    approver = FakeApprover(NO)

    result = _agent(model, tmp_path, approve=approver).run("make two files")

    assert result.stop == "dame"
    assert approver.asked == ["touch a.txt"]  # the second call is never put to the user
    assert not (tmp_path / "a.txt").exists()
    assert not (tmp_path / "b.txt").exists()

    first, second = _steps(result.trajectory)[0].tools
    assert [first.tool_call_id, second.tool_call_id] == ["call_1", "call_2"]
    assert second.is_error
    assert "not run" in second.observation.lower()


def test_calls_before_a_decline_still_run(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch a.txt", "touch b.txt")])
    approver = FakeApprover(YES, NO)

    result = _agent(model, tmp_path, approve=approver).run("make two files")

    assert result.stop == "dame"
    assert approver.asked == ["touch a.txt", "touch b.txt"]
    assert (tmp_path / "a.txt").exists()
    assert not (tmp_path / "b.txt").exists()


def test_without_an_approver_nothing_asks(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch made.txt"), text_reply("done")])

    result = _agent(model, tmp_path, approve=None).run("make a file")

    assert result.stop == "submitted"
    assert (tmp_path / "made.txt").exists()
    (record,) = _steps(result.trajectory)[0].tools
    assert record.approval is None


def test_the_trace_records_how_each_command_was_allowed(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("ls", "touch made.txt"), text_reply("done")])

    result = _agent(model, tmp_path, approve=FakeApprover(YES)).run("task")

    assert [t.approval for t in _steps(result.trajectory)[0].tools] == ["auto", "keyi"]


def test_the_next_turn_after_a_decline_sends_the_note_and_the_new_text(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch made.txt"), text_reply("ok")])
    approver = FakeApprover(Decision(approved=False, note="use make clean instead"))
    agent = _agent(model, tmp_path, approve=approver)

    with agent.session() as session:
        first = session.send("clean up")
        second = session.send("do it my way")

    assert first.stop == "dame"
    assert second.stop == "submitted"

    last = model.requests[1].messages[-1]
    assert last.role == "user"
    result, text = last.content
    assert isinstance(result, ToolResult)
    assert result.tool_call_id == "call_1"
    assert result.is_error
    assert "use make clean instead" in result.content
    assert text == TextBlock(text="do it my way")


def test_a_declined_turn_is_written_to_the_trace(tmp_path: Path) -> None:
    model = ScriptedModel([bash_call("touch made.txt")])
    agent = _agent(model, tmp_path, approve=FakeApprover(NO))

    with agent.session() as session:
        session.send("make a file")

    assert session.trajectory is not None
    records = read_trajectory(session.trajectory)
    turn_end = next(r for r in records if isinstance(r, TurnEnd))
    session_end = next(r for r in records if isinstance(r, SessionEnd))
    assert turn_end.stop == "dame"
    assert session_end.stop == "dame"


def test_tool_records_written_before_phase_5_still_load() -> None:
    old = {
        "tool_call_id": "call_1",
        "tool_name": "bash",
        "command": "ls",
        "observation": "exit code: 0\n<output>\n</output>\n",
        "is_error": False,
        "exit_code": 0,
        "timed_out": False,
        "truncated_chars": 0,
        "started_ns": 1,
        "ended_ns": 2,
    }

    assert ToolRecord.model_validate(old).approval is None
