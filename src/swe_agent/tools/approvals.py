"""Which bash commands run without asking, and what the user answered."""

import re
import shlex
from collections.abc import Callable
from pathlib import PurePosixPath

from pydantic import BaseModel


class Decision(BaseModel):
    """What the user answered when asked about one command."""

    approved: bool
    note: str | None = None


Approver = Callable[[str], Decision]


SHELL_METACHARACTERS = frozenset(";&|<>$`(){}\n")
READ_ONLY_PROGRAMS = frozenset({"cat", "grep", "head", "ls", "pwd", "stat", "tail", "wc", "which"})
READ_ONLY_GIT = frozenset({"diff", "log", "show", "status"})
FORBIDDEN_GIT_OPTIONS = ("--output", "--ext-diff")
_OPTION_PREFIX = re.compile(r"^-+[A-Za-z-]*=?")


def is_read_only(command: str) -> bool:
    """True when `command` can run without asking. When in doubt, False."""
    for c in command:
        if c in SHELL_METACHARACTERS:
            return False

    try:
        cmd = shlex.split(command)
    except ValueError:
        return False
    if len(cmd) == 0:
        return False

    condition1 = cmd[0] in READ_ONLY_PROGRAMS
    condition2 = cmd[0] == "git" and len(cmd) > 1 and cmd[1] in READ_ONLY_GIT
    condition3 = True
    for c in cmd:
        if c.startswith(FORBIDDEN_GIT_OPTIONS):
            condition3 = False
            break

    if not (condition1 or (condition2 and condition3)):
        return False

    risky = False

    for c in cmd[1:]:
        if _risky_argument(c):
            risky = True
            break

    return not risky


def _risky_argument(arg: str) -> bool:  # pyright: ignore[reportUnusedFunction]  (drop once used)
    """True when `arg` points outside the workspace or at a .env file."""
    rest = _OPTION_PREFIX.sub("", arg)
    return (
        re.sub("^[/~]", "", rest) != rest
        or ".." in PurePosixPath(rest).parts
        or ((len(PurePosixPath(rest).parts) > 0) and ".env" in PurePosixPath(rest).parts[-1])
    )
