"""The loop runs the write and edit tools: what's offered, who asks, and what's recorded.

ScriptedModel plays the model and FakeApprover plays the person at the terminal. Every test
works in pytest's tmp_path: a workspace, an agent home (conftest.py points SWE_AGENT_HOME at
tmp_path / "agent-home") with this project's memory folder, and a file outside both.
"""

import os
from pathlib import Path

import pytest

from swe_agent.core.agent import Agent
from swe_agent.memory.loader import ensure_memory_dir
from swe_agent.models.fake import ScriptedModel, bash_call, text_reply
from swe_agent.models.types import Message, ModelResponse, ToolCall, ToolResult
from swe_agent.telemetry.logger import read_trajectory
from swe_agent.telemetry.trace import SessionStart, StepRecord, ToolRecord
from swe_agent.tools.approvals import Approver, Decision
from swe_agent.tools.files import FileAccess, diff, file_access, plan_edit, plan_write

OUTSIDE_TEXT = "a file outside the workspace\n"
YES = Decision(approved=True)
NO = Decision(approved=False)


class FakeApprover:
    """Answers from a script and remembers every text it was shown."""

    def __init__(self, *answers: Decision) -> None:
        self._answers = list(answers)
        self.asked: list[str] = []

    def __call__(self, text: str) -> Decision:
        self.asked.append(text)
        assert self._answers, f"asked about {text!r}, but the script has no answer left"
        return self._answers.pop(0)


@pytest.fixture
def home() -> Path:
    home = Path(os.environ["SWE_AGENT_HOME"])
    home.mkdir()
    (home / "env").write_text("ANTHROPIC_API_KEY=not-a-real-key\n")
    return home


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "app.py").write_text("x = 1\n")
    (tmp_path / "outside.txt").write_text(OUTSIDE_TEXT)
    return workspace


@pytest.fixture
def mem(home: Path, ws: Path) -> Path:
    return ensure_memory_dir(home, ws)


@pytest.fixture
def files(home: Path, ws: Path, mem: Path) -> FileAccess:
    return file_access(ws, mem, [home / "env", ws / ".secrets"])


def _agent(
    model: ScriptedModel,
    ws: Path,
    *,
    files: FileAccess | None,
    approve: Approver | None = None,
) -> Agent:
    return Agent(
        model,
        cwd=ws,
        system_prompt="sys",
        trajectory_dir=ws.parent / "runs",  # outside the workspace the agent edits
        approve=approve,
        files=files,
    )


def _calls(*calls: ToolCall) -> ModelResponse:
    """One assistant turn that makes these tool calls."""
    return bash_call("unused").model_copy(
        update={"message": Message(role="assistant", content=list(calls))}
    )


def _write(file_path: Path | str, content: str, call_id: str = "call_1") -> ToolCall:
    return ToolCall(
        id=call_id, name="write", arguments={"file_path": str(file_path), "content": content}
    )


def _edit(file_path: Path | str, old: str, new: str, call_id: str = "call_1") -> ToolCall:
    arguments = {"file_path": str(file_path), "old_string": old, "new_string": new}
    return ToolCall(id=call_id, name="edit", arguments=arguments)


def _bash(command: str, call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name="bash", arguments={"command": command})


def _records(agent_trajectory: Path | None) -> list[ToolRecord]:
    """Every ToolRecord in the trace, in order, read back from the file."""
    assert agent_trajectory is not None
    steps = [r for r in read_trajectory(agent_trajectory) if isinstance(r, StepRecord)]
    return [record for step in steps for record in step.tools]


def _sent_back(model: ScriptedModel, request: int) -> list[ToolResult]:
    """The tool results the model got at the start of request number `request`."""
    results = model.requests[request].messages[-1].content
    assert all(isinstance(r, ToolResult) for r in results)
    return [r for r in results if isinstance(r, ToolResult)]


# --- What's offered ---


def test_without_files_only_bash_is_offered(ws: Path) -> None:
    model = ScriptedModel([text_reply("done")])

    _agent(model, ws, files=None).run("task")

    assert [spec.name for spec in model.requests[0].tools] == ["bash"]


def test_with_files_bash_write_and_edit_are_offered(ws: Path, files: FileAccess) -> None:
    model = ScriptedModel([text_reply("done")])

    result = _agent(model, ws, files=files).run("task")

    assert [spec.name for spec in model.requests[0].tools] == ["bash", "write", "edit"]
    assert result.trajectory is not None
    start = next(r for r in read_trajectory(result.trajectory) if isinstance(r, SessionStart))
    assert [spec.name for spec in start.tools] == ["bash", "write", "edit"]


def test_without_files_a_write_call_is_an_unknown_tool(ws: Path) -> None:
    model = ScriptedModel([_calls(_write(ws / "notes.md", "hi\n")), text_reply("done")])

    result = _agent(model, ws, files=None).run("task")

    (sent,) = _sent_back(model, 1)
    assert sent.is_error
    assert "unknown tool" in sent.content
    assert not (ws / "notes.md").exists()
    assert result.stop == "submitted"


# --- Asking ---


def test_a_memory_write_is_applied_without_asking(ws: Path, mem: Path, files: FileAccess) -> None:
    model = ScriptedModel([_calls(_write(mem / "build.md", "run make test\n")), text_reply("ok")])
    approver = FakeApprover()  # no answers: asking at all fails the test

    result = _agent(model, ws, files=files, approve=approver).run("remember how to build")

    assert approver.asked == []
    assert (mem / "build.md").read_text() == "run make test\n"
    (record,) = _records(result.trajectory)
    assert record.approval == "auto"
    assert result.stop == "submitted"


def test_a_repo_edit_asks_with_the_diff_and_applies_on_yes(ws: Path, files: FileAccess) -> None:
    app = ws / "src" / "app.py"
    expected = diff(plan_edit(str(app), "x = 1", "x = 42", files))  # planning writes nothing
    model = ScriptedModel([_calls(_edit(app, "x = 1", "x = 42")), text_reply("ok")])
    approver = FakeApprover(YES)

    result = _agent(model, ws, files=files, approve=approver).run("change x")

    assert approver.asked == [expected]
    assert app.read_text() == "x = 42\n"
    (record,) = _records(result.trajectory)
    assert record.approval == "keyi"
    assert not record.is_error


def test_a_declined_repo_write_ends_the_turn_and_writes_nothing(
    ws: Path, files: FileAccess
) -> None:
    app = ws / "src" / "app.py"
    model = ScriptedModel([_calls(_write(app, "x = 2\n")), text_reply("never requested")])
    approver = FakeApprover(Decision(approved=False, note="keep x at 1"))

    result = _agent(model, ws, files=files, approve=approver).run("change x")

    assert result.stop == "dame"
    assert len(model.requests) == 1  # the model isn't called again in this turn
    assert app.read_text() == "x = 1\n"
    (record,) = _records(result.trajectory)
    assert record.approval == "dame"
    assert record.is_error
    assert "declined" in record.observation.lower()
    assert "keep x at 1" in record.observation


def test_a_declined_write_gives_every_later_call_in_the_step_a_result(
    ws: Path, files: FileAccess
) -> None:
    model = ScriptedModel(
        [_calls(_write(ws / "notes.md", "hi\n", "call_1"), _bash("touch made.txt", "call_2"))]
    )
    approver = FakeApprover(NO)

    result = _agent(model, ws, files=files, approve=approver).run("task")

    assert result.stop == "dame"
    assert len(approver.asked) == 1  # the bash call is never put to the person
    assert not (ws / "notes.md").exists()
    assert not (ws / "made.txt").exists()
    first, second = _records(result.trajectory)
    assert [first.tool_call_id, second.tool_call_id] == ["call_1", "call_2"]
    assert second.is_error
    assert "not run" in second.observation.lower()


def test_without_an_approver_nothing_asks(ws: Path, mem: Path, files: FileAccess) -> None:
    """--sandbox and --yes pass no approver: both writes go through, recorded as None."""
    model = ScriptedModel(
        [
            _calls(
                _write(ws / "notes.md", "repo\n", "call_1"),
                _write(mem / "build.md", "memory\n", "call_2"),
            ),
            text_reply("ok"),
        ]
    )

    result = _agent(model, ws, files=files, approve=None).run("task")

    assert (ws / "notes.md").read_text() == "repo\n"
    assert (mem / "build.md").read_text() == "memory\n"
    assert [r.approval for r in _records(result.trajectory)] == [None, None]


def test_a_repo_write_that_changes_nothing_still_asks(ws: Path, files: FileAccess) -> None:
    model = ScriptedModel([_calls(_write(ws / "src" / "app.py", "x = 1\n")), text_reply("ok")])
    approver = FakeApprover(YES)

    _agent(model, ws, files=files, approve=approver).run("task")

    assert approver.asked == [""]


@pytest.mark.parametrize("command", ["--- /x\n+++ /x\n@@ -1 +1 @@\n touch made.txt", ""])
def test_a_command_that_would_look_like_a_diff_is_refused_unasked(
    ws: Path, files: FileAccess, command: str
) -> None:
    """The approver tells a diff from a command by its text: a bash command dressed as a diff
    would be shown as a file change, so the loop refuses it before anyone is asked."""
    model = ScriptedModel([bash_call(command), text_reply("ok")])
    approver = FakeApprover()  # no answers: asking at all fails the test

    result = _agent(model, ws, files=files, approve=approver).run("task")

    assert result.stop == "submitted"
    (sent,) = _sent_back(model, 1)
    assert sent.is_error
    assert '"--- "' in sent.content
    assert not (ws / "made.txt").exists()


def test_bash_still_asks_with_its_command(ws: Path, files: FileAccess) -> None:
    model = ScriptedModel([bash_call("touch made.txt"), text_reply("ok")])
    approver = FakeApprover(YES)

    _agent(model, ws, files=files, approve=approver).run("task")

    assert approver.asked == ["touch made.txt"]
    assert (ws / "made.txt").exists()


# --- Errors as results ---


@pytest.mark.parametrize(
    ("where", "words"),
    [("outside", "outside"), ("relative", "absolute"), ("denied", "deny")],
)
def test_a_planning_error_is_a_result_and_nothing_is_asked(
    tmp_path: Path, ws: Path, files: FileAccess, where: str, words: str
) -> None:
    file_path = {
        "outside": str(tmp_path / "outside.txt"),
        "relative": "notes.md",
        "denied": str(ws / ".secrets" / "key"),
    }[where]
    model = ScriptedModel([_calls(_write(file_path, "evil\n")), text_reply("ok")])
    approver = FakeApprover()  # no answers: asking at all fails the test

    result = _agent(model, ws, files=files, approve=approver).run("task")

    assert result.stop == "submitted"  # the turn goes on: the model is called again
    (sent,) = _sent_back(model, 1)
    assert sent.is_error
    assert words in sent.content
    (record,) = _records(result.trajectory)
    assert record.approval is None
    assert (tmp_path / "outside.txt").read_text() == OUTSIDE_TEXT
    assert not (ws / ".secrets").exists()


def test_an_edit_error_reaches_the_model(ws: Path, files: FileAccess) -> None:
    (ws / "a.txt").write_text("a\na\na\n")
    model = ScriptedModel([_calls(_edit(ws / "a.txt", "a", "b")), text_reply("ok")])

    _agent(model, ws, files=files).run("task")

    (sent,) = _sent_back(model, 1)
    assert sent.is_error
    assert "3 times" in sent.content
    assert (ws / "a.txt").read_text() == "a\na\na\n"


@pytest.mark.parametrize(
    ("name", "arguments", "field"),
    [
        ("write", {"file_path": "WS/notes.md"}, "content"),
        ("write", {"file_path": 5, "content": "hi\n"}, "file_path"),
        ("edit", {"file_path": "WS/src/app.py", "old_string": "x = 1"}, "new_string"),
        (
            "edit",
            {
                "file_path": "WS/src/app.py",
                "old_string": "x",
                "new_string": "y",
                "replace_all": "1",
            },
            "replace_all",
        ),
    ],
)
def test_wrong_or_missing_arguments_are_named(
    ws: Path, files: FileAccess, name: str, arguments: dict[str, object], field: str
) -> None:
    arguments = {
        k: v.replace("WS", str(ws)) if isinstance(v, str) else v for k, v in arguments.items()
    }
    model = ScriptedModel(
        [_calls(ToolCall(id="call_1", name=name, arguments=arguments)), text_reply("ok")]
    )

    result = _agent(model, ws, files=files, approve=FakeApprover()).run("task")

    assert result.stop == "submitted"
    (sent,) = _sent_back(model, 1)
    assert sent.is_error
    assert field in sent.content
    assert (ws / "src" / "app.py").read_text() == "x = 1\n"
    assert not (ws / "notes.md").exists()


class SwapThenYes:
    """Says yes, but first swaps ws/src for a symlink: a background command did it while
    the person was reading the diff."""

    def __init__(self, ws: Path, elsewhere: Path) -> None:
        self.ws = ws
        self.elsewhere = elsewhere

    def __call__(self, text: str) -> Decision:
        (self.ws / "src").rename(self.ws / "src-moved")
        (self.ws / "src").symlink_to(self.elsewhere)
        return YES


def test_an_apply_error_after_a_yes_is_a_result(
    tmp_path: Path, ws: Path, files: FileAccess
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    model = ScriptedModel([_calls(_write(ws / "src" / "notes.md", "evil\n")), text_reply("ok")])

    result = _agent(model, ws, files=files, approve=SwapThenYes(ws, elsewhere)).run("task")

    assert result.stop == "submitted"
    assert not (elsewhere / "notes.md").exists()
    (record,) = _records(result.trajectory)
    assert record.is_error
    assert "notes.md" in record.observation
    assert record.approval == "keyi"


# --- The edit itself ---


def test_replace_all_reaches_plan_edit(ws: Path, files: FileAccess) -> None:
    (ws / "a.txt").write_text("a\na\na\n")
    call = ToolCall(
        id="call_1",
        name="edit",
        arguments={
            "file_path": str(ws / "a.txt"),
            "old_string": "a",
            "new_string": "b",
            "replace_all": True,
        },
    )
    model = ScriptedModel([_calls(call), text_reply("ok")])

    _agent(model, ws, files=files).run("task")

    assert (ws / "a.txt").read_text() == "b\nb\nb\n"


# --- What's recorded and sent back ---


def test_the_model_sees_one_line(ws: Path, mem: Path, files: FileAccess) -> None:
    app = ws / "src" / "app.py"
    model = ScriptedModel(
        [
            _calls(
                _write(mem / "build.md", "run make test\n", "call_1"),
                _edit(app, "x = 1", "x = 42", "call_2"),
            ),
            text_reply("ok"),
        ]
    )

    _agent(model, ws, files=files).run("task")

    created, updated = _sent_back(model, 1)
    assert (created.content, created.is_error) == (f"created {mem / 'build.md'}", False)
    assert (updated.content, updated.is_error) == (f"updated {app}", False)


def test_the_trace_records_a_write_like_a_command(ws: Path, files: FileAccess) -> None:
    notes = ws / "notes.md"
    model = ScriptedModel(
        [
            _calls(_write(notes, "a\n", "call_1"), _edit(notes, "a", "b", "call_2")),
            text_reply("ok"),
        ]
    )

    result = _agent(model, ws, files=files).run("task")

    write, edit = _records(result.trajectory)
    assert (write.tool_name, write.command) == ("write", f"write {notes}")
    assert (edit.tool_name, edit.command) == ("edit", f"edit {notes}")
    for record in (write, edit):
        assert record.exit_code is None
        assert not record.timed_out
        assert not record.is_error
        assert record.truncated_chars == 0
        assert record.ended_ns >= record.started_ns
    assert notes.read_text() == "b\n"


def test_results_go_back_in_call_order(ws: Path, mem: Path, files: FileAccess) -> None:
    model = ScriptedModel(
        [
            _calls(
                _bash("echo one", "call_1"),
                _write(mem / "build.md", "two\n", "call_2"),
                _bash("echo three", "call_3"),
            ),
            text_reply("ok"),
        ]
    )

    _agent(model, ws, files=files).run("task")

    sent = _sent_back(model, 1)
    assert [r.tool_call_id for r in sent] == ["call_1", "call_2", "call_3"]
    assert "one" in sent[0].content
    assert sent[1].content == f"created {mem / 'build.md'}"
    assert "three" in sent[2].content


def test_planning_writes_nothing_before_the_answer(ws: Path, files: FileAccess) -> None:
    """The approver looks at the file while it's being asked: it must still be the old one."""
    app = ws / "src" / "app.py"
    seen: list[str] = []

    def look_then_yes(text: str) -> Decision:
        seen.append(app.read_text())
        return YES

    model = ScriptedModel([_calls(_write(app, "x = 2\n")), text_reply("ok")])

    _agent(model, ws, files=files, approve=look_then_yes).run("task")

    assert seen == ["x = 1\n"]
    assert app.read_text() == "x = 2\n"
    assert plan_write(str(app), "x = 3\n", files).before == "x = 2\n"
