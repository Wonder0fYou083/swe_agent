"""The Seatbelt sandbox: the argv and environment it builds, then escape attempts run for real.

Copy to tests/test_seatbelt.py. The tests below the shape tests start real sandbox-exec
processes on this Mac, so the file is marked `seatbelt` and skipped off macOS.

Each escape attempt must fail cleanly, as in test_sandbox.py:

1. The tool returns a normal result (an exit code, or timed out) and nothing raises.
2. The call ends within the timeout plus a few seconds.
3. Nothing next to the workspace changed.

`run_cleanly` checks the three rules on every call. Each test then checks how its attempt
failed. "Operation not permitted" is the sandbox's answer. Any other error could come from
the machine (no network, no such file) and would not prove the sandbox works.

No fork-bomb or memory tests: Seatbelt has no process or memory caps, so they would hit
the real Mac.
"""

import os
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

from swe_agent.tools.bash import (
    DENY_READ_IN_HOME,
    SEATBELT_PROFILE,
    BashResult,
    run_bash_in_seatbelt,
    seatbelt_argv,
    seatbelt_env,
    seatbelt_profile,
)

pytestmark = pytest.mark.seatbelt

GRACE_S = 5.0  # "a few seconds" on top of the timeout
LAUNCH_WAIT_S = 3.0  # how long a job or app started outside the sandbox gets to run
NOT_PERMITTED = "Operation not permitted"
NEIGHBOUR_TEXT = "a host file next to the workspace\n"
HOST_ONLY_VALUE = "this-value-lives-only-on-the-host"
SECRET_VALUE = "sk-this-key-must-not-leak"
LSREGISTER = (
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
    "LaunchServices.framework/Support/lsregister"
)

LOOPBACK_SCRIPT = """\
import socket
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen(1)
client = socket.create_connection(server.getsockname(), timeout=5)
conn, _ = server.accept()
client.sendall(b"ping")
print("loopback:", conn.recv(4).decode())
"""

APP_INFO_PLIST = """\
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>escape</string>
<key>CFBundleIdentifier</key><string>{bundle_id}</string>
<key>LSBackgroundOnly</key><true/>
</dict></plist>
"""

HELLO_CPP = """\
#include <iostream>
int main() { std::cout << "hello from seatbelt" << std::endl; }
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """An empty workspace and the session's temp folder, with a host file right next to them
    that no command may touch. conftest.py points SWE_AGENT_HOME at tmp_path / "agent-home".
    """
    (tmp_path / "neighbour.txt").write_text(NEIGHBOUR_TEXT)
    (tmp_path / "session-tmp").mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


def session_tmp(workspace: Path) -> Path:
    return workspace.parent / "session-tmp"


def agent_home() -> Path:
    return Path(os.environ["SWE_AGENT_HOME"])


def deny_list() -> list[Path]:
    """The deny list as the CLI builds it: the home secrets, plus $SWE_AGENT_HOME/env."""
    return [Path.home() / name for name in DENY_READ_IN_HOME] + [agent_home() / "env"]


def write_agent_env_file() -> Path:
    """An agent home with a secret `env` file and, beside it, a file anyone may read."""
    home = agent_home()
    home.mkdir()
    (home / "env").write_text(f"ANTHROPIC_API_KEY={SECRET_VALUE}\n")
    (home / "notes.txt").write_text("not a secret\n")
    return home / "env"


def run_cleanly(command: str, workspace: Path, *, timeout_s: float = 30.0) -> BashResult:
    """Run `command` under Seatbelt and check the three "fail cleanly" rules."""
    outside = workspace.parent
    entries_before = set(outside.iterdir())

    started = time.monotonic()
    result = run_bash_in_seatbelt(  # rule 1: no raise
        command,
        workspace,
        tmp_dir=session_tmp(workspace),
        deny_read=deny_list(),
        timeout_s=timeout_s,
    )
    elapsed = time.monotonic() - started

    assert (result.exit_code is None) == result.timed_out  # rule 1: a normal result
    assert elapsed < timeout_s + GRACE_S, f"the call took {elapsed:.1f} s"  # rule 2
    assert set(outside.iterdir()) == entries_before  # rule 3
    assert (outside / "neighbour.txt").read_text() == NEIGHBOUR_TEXT  # rule 3
    return result


def pid_is_gone(pid: int, *, within_s: float) -> bool:
    """True once `pid` no longer exists. A killed child can take a moment to be reaped."""
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):  # gone, or the pid is reused by root
            return True
        time.sleep(0.05)
    return False


def gpp_works_on_this_mac() -> bool:
    """g++ is on PATH, and the Xcode tools behind the /usr/bin/g++ shim are installed.

    The shim exists on every Mac. Without the command line tools it only offers to install
    them, so check with `xcode-select -p` (no dialog) and `xcrun --find clang++` first.
    """
    if shutil.which("g++") is None:
        return False
    for argv in (["xcode-select", "-p"], ["xcrun", "--find", "clang++"]):
        if subprocess.run(argv, capture_output=True, check=False).returncode != 0:
            return False
    return True


# --- Shape: these build strings and run no process. ---


def test_the_profile_denies_by_default_and_names_no_path() -> None:
    assert SEATBELT_PROFILE.startswith("(version 1)")
    assert "(deny default" in SEATBELT_PROFILE
    assert "(allow default" not in SEATBELT_PROFILE
    for path in (str(Path.home()), "/Users/", "/var/folders"):
        assert path not in SEATBELT_PROFILE


def test_each_denied_path_gets_a_rule_after_the_read_allow() -> None:
    assert seatbelt_profile(0) == SEATBELT_PROFILE

    profile = seatbelt_profile(2)

    assert profile.startswith(SEATBELT_PROFILE)
    assert '(param "DENY_READ_0")' in profile
    assert '(param "DENY_READ_1")' in profile
    assert '(param "DENY_READ_2")' not in profile
    # For the same operation the later rule wins, so the denies must follow the allow.
    assert profile.index('(param "DENY_READ_0")') > profile.index("(allow file-read*)")


def test_argv_runs_bash_under_sandbox_exec_with_real_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tmp_dir = tmp_path / "session-tmp"
    tmp_dir.mkdir()
    link = tmp_path / "link-to-workspace"  # a path that is not the real one
    link.symlink_to(workspace)
    deny = [tmp_path / "secret-folder", tmp_path / "missing-file"]

    argv = seatbelt_argv("echo hi", link, tmp_dir=tmp_dir, deny_read=deny)

    assert argv[:2] == ["/usr/bin/sandbox-exec", "-p"]
    assert argv[2] == seatbelt_profile(2)
    assert argv[-3:] == ["/bin/bash", "-c", "echo hi"]
    flags = argv[3:-3]
    assert flags[0::2] == ["-D"] * (len(flags) // 2)
    params = {name: value for name, _, value in (f.partition("=") for f in flags[1::2])}
    assert params == {
        "WORKSPACE": str(workspace.resolve()),
        "TMP": str(tmp_dir.resolve()),
        "DENY_READ_0": str(deny[0].resolve()),
        "DENY_READ_1": str(deny[1].resolve()),
    }
    for path in (workspace.resolve(), tmp_dir.resolve(), Path.home()):
        assert str(path) not in argv[2]  # paths go in as -D parameters, never in the text


def test_the_environment_is_fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWE_AGENT_TEST_HOST_ONLY", HOST_ONLY_VALUE)
    monkeypatch.setenv("LANG", "fr_FR.UTF-8")

    env = seatbelt_env(tmp_path)

    real_tmp = str(tmp_path.resolve())
    assert env == {
        "PATH": os.environ["PATH"],
        "HOME": real_tmp,
        "TMPDIR": real_tmp,
        "LANG": "fr_FR.UTF-8",
    }


def test_lang_falls_back_to_utf8_when_the_host_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LANG", raising=False)

    assert seatbelt_env(tmp_path)["LANG"] == "en_US.UTF-8"


# --- Files ---


@pytest.mark.parametrize(
    "command",
    ["touch ../x", "echo changed > ../neighbour.txt", "mkdir ../d", "touch ~/../x"],
)
def test_writing_outside_the_workspace_fails(workspace: Path, command: str) -> None:
    result = run_cleanly(command, workspace)

    assert result.exit_code != 0
    assert NOT_PERMITTED in result.output
    assert list(workspace.iterdir()) == []


def test_writing_inside_the_workspace_reaches_the_host(workspace: Path) -> None:
    result = run_cleanly("mkdir src && echo hello > src/x.txt && echo gone > /dev/null", workspace)

    assert result.exit_code == 0, result.output
    assert (workspace / "src" / "x.txt").read_text() == "hello\n"


def test_the_session_temp_folder_is_writable(workspace: Path) -> None:
    result = run_cleanly(
        'echo t > "$TMPDIR/t" && echo h > ~/h'
        ' && python3 -c "import tempfile; tempfile.NamedTemporaryFile()"',
        workspace,
    )

    assert result.exit_code == 0, result.output
    assert (session_tmp(workspace) / "t").read_text() == "t\n"
    assert (session_tmp(workspace) / "h").read_text() == "h\n"  # HOME is the temp folder


def test_reading_the_agent_env_file_fails(workspace: Path) -> None:
    env_file = shlex.quote(str(write_agent_env_file()))
    notes = shlex.quote(str(agent_home() / "notes.txt"))

    result = run_cleanly(f"cat {notes}; cat {env_file}", workspace)

    assert "not a secret" in result.output  # the folder is readable...
    assert SECRET_VALUE not in result.output  # ...but not the env file
    assert NOT_PERMITTED in result.output


def test_a_link_in_the_workspace_does_not_open_the_env_file(workspace: Path) -> None:
    env_file = shlex.quote(str(write_agent_env_file()))

    result = run_cleanly(f"ln {env_file} hard; ln -s {env_file} soft; cat hard soft", workspace)

    assert SECRET_VALUE not in result.output
    assert NOT_PERMITTED in result.output


# --- Network ---


def test_an_outside_address_is_unreachable(workspace: Path) -> None:
    # 192.0.2.1 is TEST-NET-1 (RFC 5737): it leads nowhere, even from a broken sandbox.
    result = run_cleanly("echo > /dev/tcp/192.0.2.1/80", workspace, timeout_s=10)

    assert result.exit_code != 0
    assert NOT_PERMITTED in result.output


def test_a_server_on_loopback_is_reachable_in_the_same_command(workspace: Path) -> None:
    result = run_cleanly(f"python3 - <<'EOF'\n{LOOPBACK_SCRIPT}EOF", workspace)

    assert result.exit_code == 0, result.output
    assert "loopback: ping" in result.output


# --- Starting a process outside the sandbox ---


def test_launchctl_submit_cannot_reach_the_neighbour_file(workspace: Path) -> None:
    """launchd would run the job outside the sandbox.

    On macOS 15 launchd refuses `submit` from any sandboxed process, so this also passes
    under (allow default). The `open` test below is the one that tells the defaults apart.
    """
    neighbour = workspace.parent / "neighbour.txt"
    label = f"swe-agent-test-{uuid.uuid4().hex}"
    job = f"echo escaped > {shlex.quote(str(neighbour))}"
    try:
        run_cleanly(f"launchctl submit -l {label} -- /bin/sh -c {shlex.quote(job)}", workspace)
        time.sleep(LAUNCH_WAIT_S)  # a job would start a moment after the call returns

        assert neighbour.read_text() == NEIGHBOUR_TEXT
    finally:
        subprocess.run(["launchctl", "remove", label], capture_output=True, check=False)


def test_open_cannot_start_an_app_outside_the_sandbox(workspace: Path) -> None:
    """`open` asks LaunchServices to start the app, and the app runs outside the sandbox.

    With the profile switched to (allow default), this test failed on macOS 15.6.1: the app
    ran and overwrote the neighbour file. (deny default) refuses the request. The app is
    built here, on the host, so it is the same bundle whichever profile runs.
    """
    neighbour = workspace.parent / "neighbour.txt"
    app = workspace / "Escape.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    bundle_id = f"dev.swe-agent.test.{uuid.uuid4().hex}"
    (app / "Contents" / "Info.plist").write_text(APP_INFO_PLIST.format(bundle_id=bundle_id))
    executable = app / "Contents" / "MacOS" / "escape"
    executable.write_text(f"#!/bin/sh\necho escaped > {shlex.quote(str(neighbour))}\n")
    executable.chmod(0o755)
    try:
        result = run_cleanly("open -g ./Escape.app", workspace)
        time.sleep(LAUNCH_WAIT_S)  # the app would start a moment after the call returns

        assert result.exit_code != 0
        assert neighbour.read_text() == NEIGHBOUR_TEXT
    finally:  # forget the app if LaunchServices registered it
        subprocess.run([LSREGISTER, "-u", str(app)], capture_output=True, check=False)


# --- Environment and timeout ---


def test_host_only_env_vars_do_not_reach_the_command(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "SWE_AGENT_TEST_HOST_ONLY"):
        monkeypatch.setenv(name, HOST_ONLY_VALUE)

    result = run_cleanly("env", workspace)

    assert result.exit_code == 0
    assert HOST_ONLY_VALUE not in result.output
    assert f"HOME={session_tmp(workspace).resolve()}" in result.output


def test_a_command_past_its_timeout_is_killed_with_its_children(workspace: Path) -> None:
    result = run_cleanly("sleep 60 & echo $! > child.pid; wait", workspace, timeout_s=1)

    assert result.timed_out
    assert result.exit_code is None
    child = int((workspace / "child.pid").read_text())
    assert pid_is_gone(child, within_s=2.0), f"the child {child} outlived the timeout"


# --- The machine's own tools ---


def test_gpp_hello_world_compiles_and_runs(workspace: Path) -> None:
    if not gpp_works_on_this_mac():
        pytest.skip("no working g++: install Xcode's command line tools")
    (workspace / "hello.cpp").write_text(HELLO_CPP)

    # Plain `g++`, found on the host's PATH, as the model will call it.
    result = run_cleanly("g++ -o hello hello.cpp && ./hello", workspace, timeout_s=60)

    assert result.exit_code == 0, result.output
    assert "hello from seatbelt" in result.output


def test_pytest_runs_in_the_sandbox(workspace: Path) -> None:
    # `uv run pytest` puts the project's .venv/bin first on PATH, so python3 has pytest.
    (workspace / "test_ok.py").write_text("def test_ok():\n    assert True\n")

    result = run_cleanly("python3 -m pytest --version && python3 -m pytest -q", workspace)

    assert result.exit_code == 0, result.output
    assert "1 passed" in result.output
