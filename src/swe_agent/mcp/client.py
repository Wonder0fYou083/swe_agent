"""One MCP server on this machine: a child process we talk to over its stdin and stdout.

Every message is one line of JSON (JSON-RPC 2.0). A request has an `id`, and the server's
answer repeats it. A notification has no `id` and gets no answer.

This file knows how to carry messages. It doesn't know what they mean: which protocol version
to speak, how to list tools and how to call one come in PR 2, on top of request().
"""

import contextlib
import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self, cast

from swe_agent.mcp.types import (
    McpClosedError,
    McpError,
    McpResponseError,
    McpTimeoutError,
    ServerConfig,
)

# One JSON-RPC message, already parsed.
JMessage = dict[str, Any]

# What a server inherits from our environment. Everything else stays here: API keys and tokens
# in the shell must not reach a program from the internet. A server that needs one gets it
# from its own `env` in mcp.json.
INHERITED_ENV = ("HOME", "LANG", "LOGNAME", "PATH", "SHELL", "TERM", "TMPDIR", "USER")

METHOD_NOT_FOUND = -32601  # JSON-RPC's code for "I don't have that method"


def server_env(config: ServerConfig, environ: Mapping[str, str]) -> dict[str, str]:
    """The environment for the server's process: the INHERITED_ENV names that `environ` has,
    then everything in config.env, which wins when a name is in both."""
    serverEnv: dict[str, str] = {}

    for env in INHERITED_ENV:
        if env in environ:
            serverEnv[env] = environ[env]
    serverEnv.update(config.env)

    return serverEnv


def encode(message: JMessage) -> bytes:
    """`message` as one line: compact JSON, UTF-8, ending in exactly one b"\\n".

    A line break inside a string must not become a real one, or the server would read half a
    message. json.dumps already writes it as the two characters \\ and n.
    """
    msg = json.dumps(message, separators=(",", ":")) + "\n"
    return msg.encode()


def decode(line: bytes) -> JMessage | None:
    """The message on one line of the server's stdout, or None when the line isn't one: not
    UTF-8, not JSON, or JSON that isn't an object.

    None, not an exception: many servers print a banner on stdout by mistake, and one stray
    line must not end the session.
    """
    try:
        message = json.loads(line.decode(encoding="utf-8"))
    except ValueError:
        return None

    return cast(JMessage, message) if isinstance(message, dict) else None


def open_log(path: Path) -> IO[bytes]:
    """`path` open for appending and reading, its folders made if needed. Only the user can
    read a new one (0600): a server may print a token in its logs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "a+b", opener=lambda name, flags: os.open(name, flags, 0o600))


def _signal_group(pid: int, signal_number: int) -> None:
    """Signal the process group that `pid` leads. Nobody left in it is fine."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal_number)


class StdioServer:
    """One running server.

        with StdioServer(config, cwd=Path.home()) as server:
            result = server.request("tools/list", {}, timeout_s=10)

    Two threads: the reader thread only reads stdout and puts each message in a queue. The
    main thread does everything else. A blocking read can't time out, but waiting on a queue
    can, and that's the whole reason for the thread.

    With `log`, the server's stderr goes to that file, and it stays after stop(). Without it,
    stderr goes to a temporary file that stop() discards.
    """

    def __init__(self, config: ServerConfig, *, cwd: Path, log: Path | None = None) -> None:
        self.config = config
        self.cwd = cwd
        self.log = log
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._stderr: IO[bytes] | None = None
        self._inbox: queue.Queue[JMessage | None] = queue.Queue()
        self._closed = False
        self._next_id = 1

    def start(self) -> None:
        """Start the process and the reader thread. Doesn't talk to the server yet.

        1. self._stderr: self.log when there is one, else a temporary file with no name on
           disk. Not a pipe: nobody would read it, and a server blocks for good once a pipe
           is full (64 KB on a Mac).
        2. Popen [command, *args] with cwd, server_env(self.config, os.environ), pipes for
           stdin and stdout, stderr to the file, and start_new_session=True. The new session
           is a new process group: stop() can reach the server's children, and a Ctrl-C at the
           terminal reaches only us.
        3. Start a thread on self._read_stdout, with daemon=True, so it can't keep swe-agent
           alive.

        An OSError (no such command, not executable, no log file) becomes McpClosedError:
        f"can't start MCP server {name!r}: {error.strerror}".
        """
        try:
            self._stderr = open_log(self.log) if self.log else tempfile.TemporaryFile()  # noqa: SIM115
            self._process = subprocess.Popen(
                cwd=self.cwd,
                args=[self.config.command, *self.config.args],
                env=server_env(self.config, os.environ),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                start_new_session=True,
            )
        except OSError as error:
            if self._stderr is not None:
                self._stderr.close()
                self._stderr = None
            raise McpClosedError(
                f"can't start MCP server {self.config.name!r}: {error.strerror}"
            ) from error
        self._reader = threading.Thread(
            target=self._read_stdout, args=(self._process.stdout,), daemon=True
        )
        self._reader.start()

    def _read_stdout(self, stdout: IO[bytes]) -> None:
        """The reader thread: decode each line of `stdout`, and put every message in the inbox.
        When the lines end, put None, whatever happened."""
        for line in stdout:
            message = decode(line)
            if message is not None:
                self._inbox.put(message)
        self._inbox.put(None)

    def send(self, method: str, params: JMessage | None = None) -> int:
        """Send a request, don't wait, and return its id. Ids count up from 1.

        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {...}}

        Leave "params" out when it is None. {} is not None: it is sent.
        """
        request: JMessage = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
        }

        if params is not None:
            request["params"] = params
        self._next_id += 1
        self._write(request)
        return request["id"]

    def notify(self, method: str, params: JMessage | None = None) -> None:
        """Send a notification: the same shape as a request, without "id". Nothing answers."""
        note: JMessage = {
            "jsonrpc": "2.0",
            "method": method,
        }

        if params is not None:
            note["params"] = params

        self._write(note)

    def wait(self, *ids: int, timeout_s: float) -> JMessage:
        """The first answer to any of the requests in `ids`, as the server sent it: a message
        with "result" or "error".

        Take messages from the inbox until one fits:

        - an answer (it has no "method") whose "id" is in `ids`: return it
        - any other answer: a late one, from a request we gave up on. Drop it.
        - a request from the server (it has "method" and "id"): self._answer(message)
        - a notification (it has "method", no "id"): drop it
        - None: set self._closed and raise McpClosedError. Put the end of stderr in it.

        Work out one deadline at the start with time.monotonic(), and give each inbox.get()
        only the time that is left. A server that sends a notification every second must not
        get a new timeout every second. At the deadline, raise McpTimeoutError.

        If self._closed is already True, raise McpClosedError at once: nothing will come.
        """
        if self._closed:
            raise McpClosedError(f"MCP server {self.config.name!r} isn't running")

        deadline = time.monotonic() + timeout_s

        while True:
            try:
                item = self._inbox.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise McpTimeoutError(
                    f"MCP server {self.config.name!r} didn't answer within {timeout_s:g} s"
                ) from None

            if item is None:
                self._closed = True
                raise McpClosedError(
                    f"MCP server {self.config.name!r} has exited: {self.stderr_tail()}"
                )
            elif "method" not in item and item.get("id") in ids:
                return item
            elif "method" in item and "id" in item:
                self._answer(item)

    def request(self, method: str, params: JMessage | None = None, *, timeout_s: float) -> JMessage:
        """Send a request, wait for its answer, and return its "result".

        - An answer with "error" becomes McpResponseError(name, code, message, data).
        - An answer that makes no sense becomes McpError, naming the server: "result" missing or
          not an object, "error" not an object, or an error with no code or message.
        - On McpTimeoutError, tell the server to stop working on it, then raise the same error:
          notify("notifications/cancelled", {"requestId": <id>, "reason": "timed out"}).
          If the server has gone by then, the timeout is still the error to raise.
        """
        request_id = self.send(method, params)
        try:
            answer = self.wait(request_id, timeout_s=timeout_s)
        except McpTimeoutError:
            with contextlib.suppress(McpClosedError):
                self.notify(
                    "notifications/cancelled", {"requestId": request_id, "reason": "timed out"}
                )
            raise

        name = self.config.name
        match answer:
            case {"error": {"code": int(code), "message": str(message), **rest}}:
                raise McpResponseError(name, code, message, rest.get("data"))
            case {"result": dict()}:
                return answer["result"]
            case _:
                raise McpError(f"MCP server {name!r} sent a malformed answer to {method!r}")

    def _answer(self, message: JMessage) -> None:
        """Answer a request the server sent us. Only servers older than 2026-07-28 do this.

        - "ping": {"jsonrpc": "2.0", "id": <the same id>, "result": {}}
        - anything else: {"jsonrpc": "2.0", "id": <the same id>,
                          "error": {"code": METHOD_NOT_FOUND, "message": "Method not found"}}
        """
        reply: JMessage = {"jsonrpc": "2.0", "id": message["id"]}
        if message["method"] == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": METHOD_NOT_FOUND, "message": "Method not found"}
        self._write(reply)

    def _write(self, message: JMessage) -> None:
        """Write encode(message) to stdin and flush.

        Raise McpClosedError when the server was never started, when self._closed is True, or
        when the write fails with an OSError (BrokenPipeError: the server has exited).
        """
        if self._closed or self._process is None or self._process.stdin is None:
            raise McpClosedError(f"MCP server {self.config.name!r} isn't running")
        try:
            self._process.stdin.write(encode(message))
            self._process.stdin.flush()
        except OSError as error:
            raise McpClosedError(f"MCP server {self.config.name!r} has exited") from error

    def stop(self, *, grace_s: float = 2.0) -> None:
        """End the server and everything it started. Never raises. A second call does nothing.

        1. Close stdin. That is how MCP says "we're done", and most servers exit on it.
        2. Wait up to grace_s. Still running? SIGTERM to the process group, wait grace_s again.
        3. Still running? SIGKILL to the group, and wait.
        4. SIGKILL the group once more, even after a clean exit: a child of the server can
           outlive it. When the group is already empty this fails, and that's fine.
        5. Join the reader thread (up to 1 s), and close the stderr file.

        Closing stdin can raise BrokenPipeError. Signalling a group that is gone raises
        ProcessLookupError, and macOS raises PermissionError when only zombies are left in it.
        """
        self._closed = True
        if self._process is None:
            return

        process = self._process
        if process.stdin is not None:
            with contextlib.suppress(OSError):
                process.stdin.close()
        for signal_number in (signal.SIGTERM, signal.SIGKILL):
            try:
                process.wait(grace_s)
                break
            except subprocess.TimeoutExpired:
                _signal_group(process.pid, signal_number)
        process.wait()
        _signal_group(process.pid, signal.SIGKILL)

        if self._reader is not None:
            self._reader.join(1)
            if process.stdout is not None and not self._reader.is_alive():
                process.stdout.close()
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        self._process = None

    def stderr_tail(self, max_bytes: int = 2_000) -> str:
        """The last `max_bytes` of the server's stderr, decoded with errors="replace" and
        stripped. "" before start() and after stop().

        Read with os.pread, not seek() and read(): the server has the same open file, so
        moving our position would move where its next line lands.
        """
        if self._stderr is None:
            return ""
        fd = self._stderr.fileno()
        start = max(0, os.fstat(fd).st_size - max_bytes)
        return os.pread(fd, max_bytes, start).decode(errors="replace").strip()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
