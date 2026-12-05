"""The `bash` tool: run one command in a fresh shell, with a timeout and capped output."""

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

from swe_agent.models.types import ToolSpec

SANDBOX_IMAGE = "swe-agent-sandbox"

BASH_SPEC = ToolSpec(
    name="bash",
    description=(
        "Run a command in bash, starting from the repository root. "
        "Each call is a fresh shell: `cd` and exported variables do not persist. "
        "Returns the exit code and the combined stdout and stderr. "
        "Commands are killed after 30 seconds. Long output is cut in the middle."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to run, e.g. `ls src`"},
        },
        "required": ["command"],
    },
)


class BashResult(BaseModel):
    command: str
    output: str  # stdout and stderr combined, after truncation
    exit_code: int | None  # None when the command was killed by the timeout
    timed_out: bool
    truncated_chars: int
    started_ns: int
    ended_ns: int


def truncate_middle(text: str, max_chars: int) -> tuple[str, int]:
    """Keep the head and tail of `text`; return (text, number of characters cut).

    Short text comes back unchanged with 0. Otherwise keep max_chars // 2 characters from
    the start and the rest from the end, joined by "\\n[... N characters omitted ...]\\n".
    """
    if max_chars <= 0:
        return ("", len(text))
    if len(text) <= max_chars:
        return (text, 0)
    head = max_chars // 2
    tail = max_chars - head
    truncated_chars = len(text) - max_chars
    output = text[:head] + f"\n[... {truncated_chars} characters omitted ...]\n" + text[-tail:]
    return (output, truncated_chars)


def run_bash(
    command: str, cwd: Path, *, timeout_s: float = 30.0, max_output_chars: int = 10_000
) -> BashResult:
    """Run `command` with /bin/bash -c in `cwd`.

    Record time.monotonic_ns() before and after. Start the process exactly as in the
    "Process groups" snippet in 04-bash-tool.md (stdin closed, stderr merged into stdout,
    its own session). On timeout kill the whole process group. Decode the bytes with
    errors="replace", then truncate_middle.
    """
    is_timeout = False
    started_ns = time.monotonic_ns()

    proc = subprocess.Popen(
        ["/bin/bash", "-c", command],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        raw, _ = proc.communicate(timeout=timeout_s)
        ended_ns = time.monotonic_ns()
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        raw, _ = proc.communicate()
        ended_ns = time.monotonic_ns()
        is_timeout = True

    code = proc.returncode
    if is_timeout:
        code = None
    output, truncate_chars = truncate_middle(raw.decode(errors="replace"), max_output_chars)

    return BashResult(
        command=command,
        output=output,
        exit_code=code,
        timed_out=is_timeout,
        truncated_chars=truncate_chars,
        started_ns=started_ns,
        ended_ns=ended_ns,
    )


SANDBOX_EXEC = "/usr/bin/sandbox-exec"

# Secrets under the home folder that no sandboxed command may read. The caller adds
# $SWE_AGENT_HOME/env: tools/ doesn't know where the agent home is (cli/ does), and
# tools/ never imports cli/. In the CLI:
#
#     deny_read = [Path.home() / name for name in DENY_READ_IN_HOME] + [agent_home() / "env"]
DENY_READ_IN_HOME: tuple[str, ...] = (".ssh", ".aws", ".config/gh", ".netrc")

# The Seatbelt profile, in SBPL (a small Scheme). It names no path from any Mac: each path
# arrives as a -D parameter and is read with (param "..."). seatbelt_profile() appends the
# read denies at the end, after (allow file-read*): for the same operation, the later rule
# wins. Every rule below is needed by a test or by an everyday command (02-seatbelt.md
# lists which); add one only when `log show` names the denial that needs it.
SEATBELT_PROFILE = """\
(version 1)

; Deny anything not allowed below. If the default were allow, `open ./Some.app` would
; ask LaunchServices to start the app, and it would run outside the sandbox. The
; message tags our denials in the system log.
(deny default (with message "swe-agent"))

; Run and fork any program. Inspect and signal only processes in this sandbox.
(allow process-exec)
(allow process-fork)
(allow process-info* (target same-sandbox))
(allow signal (target same-sandbox))

; Mach services, by exact name. libinfo: user and group names (`id -un` prints 501
; without it). membership: group membership (`g++` fails without it).
(allow mach-lookup
  (global-name "com.apple.system.opendirectoryd.libinfo")
  (global-name "com.apple.system.opendirectoryd.membership"))

; Kernel facts such as hw.ncpu (`g++` fails without them).
(allow sysctl-read)
; POSIX semaphores (Python's multiprocessing fails without them).
(allow ipc-posix-sem)

; Read anything; the deny list comes after this. Write only the workspace, the
; session's temp folder and /dev/null.
(allow file-read*)
(allow file-write*
  (subpath (param "WORKSPACE"))
  (subpath (param "TMP"))
  (literal "/dev/null"))

; Network: loopback only. DNS fails too: it is a Mach service, not allowed above.
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(allow network-outbound (remote ip "localhost:*"))
"""


def seatbelt_profile(deny_count: int) -> str:
    """SEATBELT_PROFILE plus one line for each denied path, i = 0 .. deny_count - 1:

        (deny file-read* (subpath (param "DENY_READ_0")) (with message "swe-agent"))

    `subpath` matches the path itself and everything under it, so the same rule covers a
    folder (~/.ssh) and a single file (~/.netrc). Only parameter *names* go into the text;
    seatbelt_argv passes the paths. The count must match: sandbox-exec refuses a profile
    that reads a parameter it wasn't given ("expected pattern, got boolean").
    """
    profile = SEATBELT_PROFILE
    for i in range(deny_count):
        profile += (
            f'(deny file-read* (subpath (param "DENY_READ_{i}")) (with message "swe-agent"))\n'
        )
    return profile


def seatbelt_argv(
    command: str, workspace: Path, *, tmp_dir: Path, deny_read: Sequence[Path]
) -> list[str]:
    """The argv that runs `command` with /bin/bash -c under the profile:

        /usr/bin/sandbox-exec -p <seatbelt_profile(len(deny_read))>
            -D WORKSPACE=<workspace> -D TMP=<tmp_dir>
            -D DENY_READ_0=<deny_read[0]> -D DENY_READ_1=<deny_read[1]> ...
            /bin/bash -c <command>

    Pass every path as Path.resolve(). Seatbelt matches real paths, and on macOS /tmp is
    really /private/tmp and /var is /private/var: a rule on the /var spelling of a path
    never matches. Resolve deny paths too, even ones that don't exist (~/.netrc often
    doesn't): resolve() still fixes the folders above them.
    """
    argv = [
        SANDBOX_EXEC,
        "-p",
        seatbelt_profile(len(deny_read)),
        "-D",
        f"WORKSPACE={workspace.resolve()}",
        "-D",
        f"TMP={tmp_dir.resolve()}",
    ]

    i = 0
    for path in deny_read:
        argv += ["-D", f"DENY_READ_{i}={Path.resolve(path)}"]
        i += 1  # noqa: SIM113
        # cnm wo jiu ai zhe me xie

    argv += ["/bin/bash", "-c", command]

    return argv


def seatbelt_env(tmp_dir: Path) -> dict[str, str]:
    """A fresh environment with exactly four keys:

    - PATH: the host's, so the command finds the same compilers you do;
    - HOME and TMPDIR: str(tmp_dir.resolve()), the session's temp folder;
    - LANG: the host's, or "en_US.UTF-8" when the host's is unset or empty.

    Nothing else from os.environ: API keys and tokens stay on the host.
    """
    env: dict[str, str] = {}

    env["PATH"] = os.environ["PATH"]
    env["HOME"] = env["TMPDIR"] = str(tmp_dir.resolve())
    env["LANG"] = os.environ.get("LANG") or "en_US.UTF-8"

    return env


def run_bash_in_seatbelt(
    command: str,
    cwd: Path,
    *,
    tmp_dir: Path,
    deny_read: Sequence[Path],
    timeout_s: float = 30.0,
    max_output_chars: int = 10_000,
) -> BashResult:
    """run_bash, under Seatbelt.

    Copy run_bash's body and change only the Popen call: its argv is
    seatbelt_argv(command, cwd, tmp_dir=..., deny_read=...), and it gets
    env=seatbelt_env(tmp_dir). Keep the rest as it is: cwd, stdin closed, stderr merged
    into stdout, start_new_session=True, os.killpg on timeout, errors="replace",
    truncate_middle.

    sandbox-exec applies the profile and then execs bash in the same process. So proc.pid
    is bash's pid, it leads its own process group, and killpg still reaches every child.

    tmp_dir must already exist. The caller makes it once per session (tempfile.mkdtemp)
    and removes it at the end. Callers bind tmp_dir and deny_read with functools.partial,
    so the result fits RunCommand = Callable[[str, Path], BashResult]:

        run_command = functools.partial(
            run_bash_in_seatbelt, tmp_dir=session_tmp, deny_read=deny_read
        )
    """
    is_timeout = False

    argv = seatbelt_argv(command, cwd, tmp_dir=tmp_dir, deny_read=deny_read)
    env = seatbelt_env(tmp_dir)

    started_ns = time.monotonic_ns()

    proc = subprocess.Popen(
        argv,
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    try:
        raw, _ = proc.communicate(timeout=timeout_s)
        ended_ns = time.monotonic_ns()
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        raw, _ = proc.communicate()
        ended_ns = time.monotonic_ns()
        is_timeout = True

    code = proc.returncode
    if is_timeout:
        code = None
    output, truncate_chars = truncate_middle(raw.decode(errors="replace"), max_output_chars)

    return BashResult(
        command=command,
        output=output,
        exit_code=code,
        timed_out=is_timeout,
        truncated_chars=truncate_chars,
        started_ns=started_ns,
        ended_ns=ended_ns,
    )


def format_observation(result: BashResult) -> str:
    """The text the model sees for one command:

        exit code: 1
        <output>
        ...output...
        </output>

    On timeout, replace the first line with
    "timed out; the command and its child processes were killed".
    """
    s = ""
    if result.timed_out:
        s += "timed out; the command and its child processes were killed\n"
    else:
        s += f"exit code: {result.exit_code}\n"
    s += "<output>\n"
    s += result.output
    if result.output and not result.output.endswith("\n"):
        s += "\n"  # most output already ends with one; adding another left a blank line
    s += "</output>\n"
    return s


def sandbox_argv(command: str, workspace: Path, name: str) -> list[str]:
    argv: list[str] = []
    argv += [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "-v",
        str(workspace) + ":/workspace",
        "-w",
        "/workspace",
        "--tmpfs",
        "/tmp:size=64m",
        "-e",
        "HOME=/tmp",
        "--memory",
        "1g",
        "--memory-swap",
        "1g",
        "--cpus",
        "1",
        "--pids-limit",
        "256",
        "--user",
        str(os.getuid()) + ":" + str(os.getgid()),
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pull",
        "never",
        SANDBOX_IMAGE,
        "bash",
        "-c",
        command,
    ]
    return argv


def run_bash_in_sandbox(
    command: str, cwd: Path, *, timeout_s: float = 30.0, max_output_chars: int = 10_000
) -> BashResult:
    name = f"swe-{uuid4().hex}"
    argv = sandbox_argv(command=command, workspace=cwd.resolve(), name=name)

    is_timeout = False
    started_ns = time.monotonic_ns()

    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        raw, _ = proc.communicate(timeout=timeout_s)
        ended_ns = time.monotonic_ns()
    except subprocess.TimeoutExpired:
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
        try:
            raw, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            raw, _ = proc.communicate()
        ended_ns = time.monotonic_ns()
        is_timeout = True

    code = proc.returncode
    if is_timeout:
        code = None
    output, truncate_chars = truncate_middle(raw.decode(errors="replace"), max_output_chars)

    return BashResult(
        command=command,
        output=output,
        exit_code=code,
        timed_out=is_timeout,
        truncated_chars=truncate_chars,
        started_ns=started_ns,
        ended_ns=ended_ns,
    )
