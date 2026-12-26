"""A fake MCP server for the tests: one JSON message per line, no network, only the standard
library. The method name picks what it does, so each test reads on its own.

    echo           answers with the params it got
    seen           answers with every message received so far, this one included
    error          answers with a JSON-RPC error
    broken         answers with neither a result nor an error
    broken_error   answers with an error that is only a string
    hang           never answers
    late           answers only when the next request arrives, before answering that one
    banner         prints lines that aren't messages, then answers
    notice         sends a notification, then answers
    chatter        sends a notification every 50 ms and never answers
    ask_client     sends the client a ping and a roots/list, answers with the client's answers
    environment    answers with its environment and working folder
    flood_stderr   writes 1 MB to stderr, then answers
    spawn_child    starts a process that would run for a minute, answers with its pid
    crash          writes to stderr and exits with 3, without answering

With --stubborn, it ignores the end of stdin and SIGTERM: only SIGKILL ends it
(or 30 seconds, so a half-written stop() leaves nothing running for good).
"""

import json
import os
import signal
import subprocess
import sys
import time
from typing import Any

seen: list[dict[str, Any]] = []
late: list[int] = []


def send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()


def receive() -> dict[str, Any]:
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    message = json.loads(line)
    seen.append(message)
    return message


def ask_client() -> list[dict[str, Any]]:
    """Both requests go out first, with ids of two types: a client must send back the same."""
    send({"id": "from-server", "method": "ping"})
    send({"id": 1, "method": "roots/list"})
    return [receive(), receive()]


def handle(message: dict[str, Any]) -> None:
    if "id" not in message:
        return  # a notification: remembered in `seen`, never answered
    request_id, method = message["id"], message["method"]
    while late:
        send({"id": late.pop(0), "result": {"late": True}})

    result: dict[str, Any] = {}
    match method:
        case "hang":
            return
        case "late":
            late.append(request_id)
            return
        case "error":
            error = {"code": -32602, "message": "Unknown tool", "data": {"tool": "nope"}}
            send({"id": request_id, "error": error})
            return
        case "broken":
            send({"id": request_id})
            return
        case "broken_error":
            send({"id": request_id, "error": "oops"})
            return
        case "crash":
            sys.stderr.write("boom: no token\n")
            sys.exit(3)
        case "chatter":
            while True:
                send({"method": "notifications/progress", "params": {}})
                time.sleep(0.05)
        case "banner":
            sys.stdout.write("Fake server v1 ready!\n\n[1, 2]\n")
            sys.stdout.flush()
        case "notice":
            send({"method": "notifications/message", "params": {"data": "working"}})
        case "ask_client":
            result = {"answers": ask_client()}
        case "seen":
            result = {"messages": seen}
        case "environment":
            result = {"env": dict(os.environ), "cwd": os.getcwd()}
        case "flood_stderr":
            sys.stderr.write("x" * 1_000_000 + "\nlast line\n")
            sys.stderr.flush()
        case "spawn_child":
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            result = {"pid": child.pid}
        case _:
            result = {"params": message.get("params"), "had_params": "params" in message}
    send({"id": request_id, "result": result})


def main() -> None:
    stubborn = "--stubborn" in sys.argv
    if stubborn:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        while True:
            handle(receive())
    except SystemExit:
        if not stubborn:
            raise
    time.sleep(30)  # far longer than any test waits, but it never stays behind for good


if __name__ == "__main__":
    main()
