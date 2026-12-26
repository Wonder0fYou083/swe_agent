"""Types for the MCP client: how to start one server, and what can go wrong with it."""

from typing import Any

from pydantic import BaseModel


class ServerConfig(BaseModel):
    """One entry of ~/.swe-agent/mcp.json. The CLI reads the file (PR 4)."""

    name: str
    command: str
    args: list[str] = []
    env: dict[str, str] = {}


class McpError(Exception):
    """Something went wrong with an MCP server. The agent loop turns it into a tool error,
    so the message must make sense to the model: it names the server and the reason."""


class McpClosedError(McpError):
    """The server isn't running: it never started, it exited, or we stopped it."""


class McpTimeoutError(McpError):
    """The server didn't answer in time. It may still be running."""


class McpResponseError(McpError):
    """The server answered with a JSON-RPC error instead of a result."""

    def __init__(self, server: str, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"MCP server {server!r} answered with error {code}: {message}")
        self.code = code
        self.data = data
