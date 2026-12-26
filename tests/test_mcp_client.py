"""One MCP server as a child process. Nothing here uses the network or a model.

The server is tests/fixtures/fake_mcp_server.py: the method name picks what it does.
"""

import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from swe_agent.mcp.client import StdioServer, decode, encode, server_env
from swe_agent.mcp.types import (
    McpClosedError,
    McpError,
    McpResponseError,
    McpTimeoutError,
    ServerConfig,
)

FAKE = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"


def config(*flags: str, **env: str) -> ServerConfig:
    return ServerConfig(name="fake", command=sys.executable, args=[str(FAKE), *flags], env=env)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[StdioServer]:
    """A started server, stopped at the end however the test went."""
    fake = StdioServer(config(), cwd=tmp_path)
    fake.start()
    yield fake
    fake.stop(grace_s=0.3)


def is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until_gone(pid: int, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not is_running(pid):
            return True
        time.sleep(0.02)
    return False


# --- the environment ---


def test_a_server_inherits_only_the_names_on_the_list() -> None:
    environ = {"PATH": "/bin", "HOME": "/h", "ANTHROPIC_API_KEY": "sk-secret", "FOO": "1"}

    assert server_env(config(), environ) == {"PATH": "/bin", "HOME": "/h"}


def test_the_config_env_is_added_and_wins() -> None:
    env = server_env(config(TOKEN="t", PATH="/mine"), {"PATH": "/bin", "HOME": "/h"})

    assert env == {"PATH": "/mine", "HOME": "/h", "TOKEN": "t"}


# --- one message, one line ---


def test_encode_is_one_line_even_with_line_breaks_inside() -> None:
    line = encode({"id": 1, "text": "a\nb\r\nc"})

    assert line.endswith(b"\n")
    assert line.count(b"\n") == 1
    assert json.loads(line) == {"id": 1, "text": "a\nb\r\nc"}


def test_encode_is_compact() -> None:
    assert encode({"id": 1, "method": "ping"}) == b'{"id":1,"method":"ping"}\n'


def test_decode_reads_a_message() -> None:
    assert decode('{"id": 1, "result": {"text": "é"}}\n'.encode()) == {
        "id": 1,
        "result": {"text": "é"},
    }


@pytest.mark.parametrize(
    "line", [b"Server ready!\n", b"\n", b"", b"[1, 2]\n", b"3\n", b"null\n", b'{"a": "\xff"}\n']
)
def test_decode_gives_none_for_anything_else(line: bytes) -> None:
    assert decode(line) is None


# --- start ---


def test_the_server_gets_our_folder_and_the_short_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    with StdioServer(config(TOKEN="t"), cwd=tmp_path) as server:
        result = server.request("environment", timeout_s=10)

    assert Path(result["cwd"]).resolve() == tmp_path.resolve()
    assert result["env"]["TOKEN"] == "t"
    assert "ANTHROPIC_API_KEY" not in result["env"]


def test_a_command_that_does_not_exist(tmp_path: Path) -> None:
    server = StdioServer(ServerConfig(name="gone", command="no-such-program-xyz"), cwd=tmp_path)

    with pytest.raises(McpClosedError, match="can't start MCP server 'gone': No such file"):
        server.start()
    server.stop()  # stopping a server that never started is fine


# --- the log ---


def test_the_log_is_kept_after_the_server_stops(tmp_path: Path) -> None:
    program = "import sys; sys.stderr.write('boom: no token\\n')"
    talker = ServerConfig(name="talker", command=sys.executable, args=["-c", program])
    log = tmp_path / "logs" / "mcp" / "talker.log"  # the folders don't exist yet

    for _ in range(2):
        with StdioServer(talker, cwd=tmp_path, log=log) as server:
            assert server._process is not None
            server._process.wait(10)

    assert log.read_text() == "boom: no token\n" * 2  # the second run adds to the first
    assert log.stat().st_mode & 0o777 == 0o600


def test_a_log_that_cannot_be_opened(tmp_path: Path) -> None:
    server = StdioServer(config(), cwd=tmp_path, log=tmp_path)  # a folder, not a file

    with pytest.raises(McpClosedError, match="can't start MCP server 'fake': Is a directory"):
        server.start()


# --- a request and its answer ---


def test_a_request_returns_the_result(server: StdioServer) -> None:
    params = {"name": "x", "text": "two\nlines, é"}

    assert server.request("echo", params, timeout_s=10)["params"] == params


def test_the_message_on_the_wire(server: StdioServer) -> None:
    server.notify("notifications/initialized")
    server.request("echo", {}, timeout_s=10)
    messages = server.request("seen", timeout_s=10)["messages"]

    assert messages == [
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 1, "method": "echo", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "seen"},
    ]


def test_an_error_answer_raises_with_its_code_and_data(server: StdioServer) -> None:
    with pytest.raises(McpResponseError, match=r"'fake' answered with error -32602: Unknown tool"):
        server.request("error", timeout_s=10)
    with pytest.raises(McpResponseError) as caught:
        server.request("error", timeout_s=10)

    assert caught.value.code == -32602
    assert caught.value.data == {"tool": "nope"}
    assert server.request("echo", timeout_s=10)["params"] is None  # the server still works


@pytest.mark.parametrize("method", ["broken", "broken_error"])
def test_an_answer_that_makes_no_sense_is_an_mcp_error(server: StdioServer, method: str) -> None:
    """The agent loop catches McpError only. A KeyError or TypeError would end the session."""
    with pytest.raises(McpError, match="'fake'"):
        server.request(method, timeout_s=10)


@pytest.mark.parametrize("method", ["banner", "notice"])
def test_other_lines_before_the_answer_are_skipped(server: StdioServer, method: str) -> None:
    assert server.request(method, timeout_s=10) == {}


def test_a_lot_of_stderr_does_not_block_the_server(server: StdioServer) -> None:
    assert server.request("flood_stderr", timeout_s=10) == {}
    assert server.stderr_tail().endswith("last line")
    assert len(server.stderr_tail()) <= 2_000
    assert server.stderr_tail(9) == "ast line"  # the last 9 bytes, stripped


# --- waiting ---


def test_a_silent_server_times_out_and_is_told(server: StdioServer) -> None:
    started = time.monotonic()
    with pytest.raises(McpTimeoutError, match="'fake'"):
        server.request("hang", timeout_s=0.3)
    assert 0.25 < time.monotonic() - started < 3

    messages = server.request("seen", timeout_s=10)["messages"]
    assert messages[1]["method"] == "notifications/cancelled"
    assert messages[1]["params"]["requestId"] == 1
    assert "id" not in messages[1]


def test_notifications_do_not_extend_the_timeout(server: StdioServer) -> None:
    started = time.monotonic()
    with pytest.raises(McpTimeoutError):
        server.request("chatter", timeout_s=0.5)
    assert time.monotonic() - started < 3


def test_a_late_answer_is_never_given_to_the_next_request(server: StdioServer) -> None:
    with pytest.raises(McpTimeoutError):
        server.request("late", timeout_s=0.3)

    result = server.request("echo", {"n": 2}, timeout_s=10)  # the late answer arrives first
    assert result["params"] == {"n": 2}


def test_wait_takes_the_first_of_several(server: StdioServer) -> None:
    """PR 2 needs this: it asks an old and a new question, and takes whichever is answered."""
    silent = server.send("hang")
    answered = server.send("echo", {"n": 1})

    message = server.wait(silent, answered, timeout_s=10)

    assert message["id"] == answered
    assert message["result"]["params"] == {"n": 1}


def test_wait_returns_an_error_answer_as_it_is(server: StdioServer) -> None:
    message = server.wait(server.send("error"), timeout_s=10)

    assert message["error"]["code"] == -32602


def test_the_servers_own_requests_are_answered(server: StdioServer) -> None:
    ping, roots = server.request("ask_client", timeout_s=10)["answers"]

    assert ping == {"jsonrpc": "2.0", "id": "from-server", "result": {}}
    assert roots["id"] == 1  # the server counts its own ids: this is not our request 1
    assert roots["error"]["code"] == -32601
    assert "result" not in roots


# --- a server that dies ---


def test_a_crash_says_what_the_server_said(server: StdioServer) -> None:
    with pytest.raises(McpClosedError, match=r"(?s)'fake'.*boom: no token"):
        server.request("crash", timeout_s=10)


def test_after_a_crash_every_call_fails_at_once(server: StdioServer) -> None:
    with pytest.raises(McpClosedError):
        server.request("crash", timeout_s=10)

    started = time.monotonic()
    with pytest.raises(McpClosedError):
        server.request("echo", timeout_s=10)
    with pytest.raises(McpClosedError):
        server.wait(1, timeout_s=10)
    assert time.monotonic() - started < 3


def test_writing_to_a_server_that_just_died(server: StdioServer) -> None:
    """Nothing has read the inbox yet, so the write itself is the first to find out."""
    assert server._process is not None
    server.send("crash")
    server._process.wait(10)

    with pytest.raises(McpClosedError, match="'fake'"):
        server.send("echo")


# --- stop ---


def test_stop_ends_the_server_and_can_be_called_twice(tmp_path: Path) -> None:
    server = StdioServer(config(), cwd=tmp_path)
    server.start()
    assert server._process is not None
    pid = server._process.pid
    started = time.monotonic()
    server.stop()
    server.stop()

    assert time.monotonic() - started < 1.5  # it exits when stdin closes: no need for signals
    assert not is_running(pid)
    assert server.stderr_tail() == ""
    with pytest.raises(McpClosedError):
        server.request("echo", timeout_s=10)


def test_a_server_that_ignores_us_is_killed(tmp_path: Path) -> None:
    server = StdioServer(config("--stubborn"), cwd=tmp_path)
    server.start()
    server.request("echo", timeout_s=10)  # it is up, so it ignores SIGTERM by now
    assert server._process is not None
    pid = server._process.pid

    server.stop(grace_s=0.2)

    assert not is_running(pid)


@pytest.mark.parametrize("flags", [[], ["--stubborn"]])
def test_the_servers_children_stop_too(tmp_path: Path, flags: list[str]) -> None:
    server = StdioServer(config(*flags), cwd=tmp_path)
    server.start()
    child = server.request("spawn_child", timeout_s=10)["pid"]
    assert is_running(child)

    server.stop(grace_s=0.2)

    assert wait_until_gone(child)


def test_the_server_is_in_its_own_process_group(server: StdioServer) -> None:
    """So a Ctrl-C at the terminal reaches swe-agent, which then stops the server itself."""
    assert server._process is not None

    assert os.getpgid(server._process.pid) == server._process.pid != os.getpgid(0)


def test_with_stops_the_server_when_the_body_raises(tmp_path: Path) -> None:
    pids: list[int] = []

    def session() -> None:
        with StdioServer(config(), cwd=tmp_path) as server:
            assert server._process is not None
            pids.append(server._process.pid)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        session()

    assert not is_running(pids[0])
