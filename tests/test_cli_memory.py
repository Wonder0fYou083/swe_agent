"""Memory and the file tools in `run` and `chat`: what goes into the system prompt, where
write and edit may write, the stops at session start, and the approval prompt for a diff.

No network: the model is a ScriptedModel, or a stand-in Agent records how the CLI built it.
conftest.py points SWE_AGENT_HOME at tmp_path / "agent-home" for every test. The repo is
tmp_path / "repo", so the memory folder is outside it, as it is in real use.
"""

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import pytest
from typer.testing import CliRunner, Result

from swe_agent.cli.main import agent_home, app, deny_read, session_tmp_dir
from swe_agent.core.agent import RunResult
from swe_agent.memory.loader import memory_dir
from swe_agent.models.fake import ScriptedModel, bash_call, text_reply
from swe_agent.models.types import Message, ModelResponse, ToolCall
from swe_agent.tools.bash import run_bash_in_seatbelt
from swe_agent.tools.files import FileAccess

SECRET = "sk-not-a-real-key-123"


class _FakeSession:
    turns = 0
    cost_usd = 0.0
    trajectory: Path | None = None

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def send(self, text: str) -> RunResult:
        self.turns += 1
        return RunResult(
            session_id="s", stop="submitted", steps=1, cost_usd=0.0, final_text="", trajectory=None
        )


class _FakeAgent:
    """Stands in for Agent: records the keyword arguments the CLI built it with."""

    built: ClassVar[list[dict[str, object]]] = []

    def __init__(self, model: object, **kwargs: object) -> None:
        _FakeAgent.built.append(kwargs)

    def run(self, task: str) -> RunResult:
        return RunResult(
            session_id="s", stop="submitted", steps=1, cost_usd=0.0, final_text="", trajectory=None
        )

    def session(self) -> _FakeSession:
        return _FakeSession()


@pytest.fixture
def fake_agent(monkeypatch: pytest.MonkeyPatch) -> type[_FakeAgent]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("swe_agent.cli.main.build_model", lambda *a, **k: ScriptedModel([]))
    monkeypatch.setattr("swe_agent.cli.main.Agent", _FakeAgent)
    monkeypatch.setattr("swe_agent.cli.main.is_interactive", lambda: True)
    monkeypatch.setattr("swe_agent.cli.main.seatbelt_problem", lambda: None)
    monkeypatch.setattr("swe_agent.cli.main.sandbox_problem", lambda: None)
    _FakeAgent.built = []
    return _FakeAgent


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[ModelResponse]], ScriptedModel]:
    """The real Agent on a scripted model: give it the replies, get the model."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("swe_agent.cli.main.seatbelt_problem", lambda: None)

    def use(responses: list[ModelResponse]) -> ScriptedModel:
        model = ScriptedModel(responses)
        monkeypatch.setattr("swe_agent.cli.main.build_model", lambda *a, **k: model)
        return model

    return use


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n")
    return repo


def _home() -> Path:
    home = agent_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    return home


def _memory(repo: Path) -> Path:
    """Where this repo's memory folder is (or will be)."""
    return memory_dir(_home(), repo)


def _run(repo: Path, *flags: str) -> Result:
    return CliRunner().invoke(app, ["run", "x", "--cwd", str(repo), *flags])


def _built(fake_agent: type[_FakeAgent]) -> dict[str, object]:
    [kwargs] = fake_agent.built
    return kwargs


def _calls(*calls: ToolCall) -> ModelResponse:
    """One assistant turn that makes these tool calls."""
    return bash_call("unused").model_copy(
        update={"message": Message(role="assistant", content=list(calls))}
    )


def _write(path: Path, content: str, call_id: str = "call_1") -> ToolCall:
    arguments = {"file_path": str(path), "content": content}
    return ToolCall(id=call_id, name="write", arguments=arguments)


def _edit(path: Path, old: str, new: str) -> ToolCall:
    arguments = {"file_path": str(path), "old_string": old, "new_string": new}
    return ToolCall(id="call_1", name="edit", arguments=arguments)


def _save_memories(repo: Path) -> None:
    """A user AGENTS.md, a project AGENTS.md and an index with one line."""
    (_home() / "AGENTS.md").write_text("Prefer small functions.\n")
    (repo / "AGENTS.md").write_text("Run make test, not pytest.\n")
    _memory(repo).mkdir(parents=True)
    (_memory(repo) / "MEMORY.md").write_text("- [Build](build.md): make test\n")


# --- What the file tools get ---


@pytest.mark.parametrize("flags", [[], ["--sandbox"], ["--yes"]])
def test_the_file_tools_get_the_repo_and_the_memory_folder(
    repo: Path, fake_agent: type[_FakeAgent], flags: list[str]
) -> None:
    result = _run(repo, *flags)

    assert result.exit_code == 0, result.output
    files = _built(fake_agent)["files"]
    assert isinstance(files, FileAccess)
    assert files.workspace == repo.resolve()
    assert files.memory_dir == _memory(repo)
    assert _memory(repo).is_dir()  # made at session start, so the first write needs no mkdir
    assert (agent_home() / "env").resolve() in files.deny_read  # the API key file
    assert (Path.home() / ".ssh").resolve() in files.deny_read


def test_docker_has_no_file_tools_and_no_memory_folder(
    repo: Path, fake_agent: type[_FakeAgent]
) -> None:
    (repo / "AGENTS.md").write_text("Run make test, not pytest.\n")

    result = _run(repo, "--docker")

    assert result.exit_code == 0, result.output
    kwargs = _built(fake_agent)
    assert kwargs["files"] is None
    assert not _memory(repo).exists()
    prompt = str(kwargs["system_prompt"])
    assert "Run make test, not pytest." in prompt  # memory is still loaded
    assert "memory folder" not in prompt


def test_no_memory_still_gives_the_file_tools_the_repo(
    repo: Path, fake_agent: type[_FakeAgent]
) -> None:
    result = _run(repo, "--no-memory")

    assert result.exit_code == 0, result.output
    files = _built(fake_agent)["files"]
    assert isinstance(files, FileAccess)
    assert files.workspace == repo.resolve()
    assert files.memory_dir is None
    assert not _memory(repo).exists()


# --- The system prompt ---


@pytest.mark.parametrize("command", ["run", "chat"])
def test_the_prompt_has_the_repo_the_memory_folder_and_the_loaded_memory(
    repo: Path, fake_agent: type[_FakeAgent], command: str
) -> None:
    _save_memories(repo)
    args = [command, *(["x"] if command == "run" else []), "--cwd", str(repo)]

    result = CliRunner().invoke(app, args, input="exit\n")

    assert result.exit_code == 0, result.output
    prompt = str(_built(fake_agent)["system_prompt"])
    assert f"The repository is {repo.resolve()}." in prompt
    assert f"You have a memory folder for this project: {_memory(repo)}" in prompt
    assert "{repo}" not in prompt
    assert "{memory_dir}" not in prompt
    # In order: the prompt, how to save a memory, the user's file, the project's, the index.
    order = [
        "You have three tools",
        "To save a memory",
        "Prefer small functions.",
        "Run make test, not pytest.",
        "> - [Build](build.md): make test",
    ]
    assert [prompt.index(text) for text in order] == sorted(prompt.index(t) for t in order)


def test_no_memory_loads_nothing(repo: Path, fake_agent: type[_FakeAgent]) -> None:
    _save_memories(repo)

    result = _run(repo, "--no-memory")

    assert result.exit_code == 0, result.output
    prompt = str(_built(fake_agent)["system_prompt"])
    assert "Prefer small functions." not in prompt
    assert "Run make test" not in prompt
    assert "MEMORY.md" not in prompt
    assert "memory folder" not in prompt


# --- Stops at session start ---


@pytest.mark.parametrize("link", ["memory", "slug"])
def test_a_symlink_on_the_way_to_the_memory_folder_stops_the_session(
    repo: Path, fake_agent: type[_FakeAgent], link: str
) -> None:
    folder = _memory(repo)
    linked = folder if link == "memory" else folder.parent
    linked.parent.mkdir(parents=True)
    linked.symlink_to(_home())  # writes "into memory" would land in the agent home

    result = _run(repo, "--sandbox")

    assert result.exit_code == 1
    assert "symlink" in result.output
    assert "--no-memory" in result.output
    assert fake_agent.built == []


def test_an_agents_md_that_leads_to_the_key_stops_the_session_unread(
    repo: Path, fake_agent: type[_FakeAgent]
) -> None:
    (_home() / "env").write_text(f"ANTHROPIC_API_KEY={SECRET}\n")
    (repo / "AGENTS.md").symlink_to(_home() / "env")

    result = _run(repo, "--sandbox")

    assert result.exit_code == 1
    assert "secret" in result.output
    assert SECRET not in result.output
    assert fake_agent.built == []


def test_an_agents_md_that_is_not_text_stops_the_session(
    repo: Path, fake_agent: type[_FakeAgent]
) -> None:
    (repo / "AGENTS.md").write_bytes(b"\xff\xfe not utf-8")

    result = _run(repo)

    assert result.exit_code == 1
    assert "not UTF-8" in result.output
    assert fake_agent.built == []


def test_no_memory_skips_the_checks_too(repo: Path, fake_agent: type[_FakeAgent]) -> None:
    (repo / "AGENTS.md").write_bytes(b"\xff\xfe not utf-8")
    _memory(repo).parent.mkdir(parents=True)
    _memory(repo).symlink_to(_home())

    result = _run(repo, "--no-memory")

    assert result.exit_code == 0, result.output


# --- The whole thing, on the real Agent ---


def test_a_memory_saved_under_the_sandbox_is_in_the_next_sessions_prompt(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    scripted: Callable[[list[ModelResponse]], ScriptedModel],
) -> None:
    folder = _memory(repo)
    scripted(
        [
            _calls(
                _write(folder / "build.md", "Run make test.\n", "call_1"),
                _write(folder / "MEMORY.md", "- [Build](build.md): make test\n", "call_2"),
            ),
            text_reply("Saved."),
        ]
    )

    args = ["chat", "--cwd", str(repo), "--sandbox"]
    first = CliRunner().invoke(app, args, input="remember: run make test\nexit\n")

    assert first.exit_code == 0, first.output
    assert "Apply it?" not in first.output  # a memory write never asks
    assert (folder / "build.md").read_text() == "Run make test.\n"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")  # each session takes it out of env
    model = scripted([text_reply("ok")])
    second = CliRunner().invoke(app, ["run", "build it", "--cwd", str(repo), "--sandbox"])

    assert second.exit_code == 0, second.output
    assert "> - [Build](build.md): make test" in model.requests[0].system


def test_a_repo_edit_on_the_host_shows_the_diff_and_asks(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    scripted: Callable[[list[ModelResponse]], ScriptedModel],
) -> None:
    monkeypatch.setattr("swe_agent.cli.main.is_interactive", lambda: True)
    app_py = repo.resolve() / "app.py"
    scripted([_calls(_edit(app_py, "x = 1", "x = 2")), text_reply("Changed x.")])

    result = CliRunner().invoke(app, ["chat", "--cwd", str(repo)], input="change x\ny\nexit\n")

    assert result.exit_code == 0, result.output
    assert f"--- {app_py}\n+++ {app_py}\n" in result.output
    assert "-x = 1\n+x = 2\nApply it? [y]es, [n]o:" in result.output
    assert f"\nedit {app_py}\n  updated {app_py}\n" in result.output
    assert app_py.read_text() == "x = 2\n"


def test_a_memory_write_on_the_host_never_asks(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    scripted: Callable[[list[ModelResponse]], ScriptedModel],
) -> None:
    monkeypatch.setattr("swe_agent.cli.main.is_interactive", lambda: True)
    note = _memory(repo) / "build.md"
    scripted([_calls(_write(note, "Run make test.\n")), text_reply("Saved.")])

    result = CliRunner().invoke(app, ["chat", "--cwd", str(repo)], input="remember it\nexit\n")

    assert result.exit_code == 0, result.output
    assert "Apply it?" not in result.output
    assert "Run it?" not in result.output
    assert note.read_text() == "Run make test.\n"


# --- Seatbelt still keeps bash out of the memory folder ---


@pytest.mark.seatbelt
def test_under_seatbelt_bash_cannot_write_the_memory_folder(repo: Path) -> None:
    folder = _memory(repo)
    folder.mkdir(parents=True)

    with session_tmp_dir() as tmp_dir:
        result = run_bash_in_seatbelt(
            f"echo hi > '{folder}/note.md'", repo, tmp_dir=tmp_dir, deny_read=deny_read()
        )

    assert result.exit_code != 0
    assert not (folder / "note.md").exists()
