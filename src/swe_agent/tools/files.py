"""The `write` and `edit` tools: change one file from the harness, the way Claude Code does.

They run in swe_agent's own process, outside any sandbox, so no kernel checks their paths:
the code below does. A change is planned first (checked, read, computed, nothing written),
so the loop can show its diff and ask, and applied after.
"""

import difflib
import errno
import os
import stat
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from swe_agent.models.types import ToolSpec

WRITE_SPEC = ToolSpec(
    name="write",
    description=(
        "Write a file: create it, or replace everything in it. "
        "file_path must be an absolute path. Folders that don't exist yet are made. "
        "Only files inside the repository or your memory folder can be written. "
        "To change part of a file, use edit."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The file's absolute path"},
            "content": {"type": "string", "description": "The file's whole new text"},
        },
        "required": ["file_path", "content"],
    },
)

EDIT_SPEC = ToolSpec(
    name="edit",
    description=(
        "Change a file by replacing old_string with new_string. "
        "old_string must match the file exactly, spaces and line breaks included, and occur "
        "exactly once: include enough of the text around it to make it unique, or set "
        "replace_all to replace every occurrence. "
        "file_path must be an absolute path. "
        "Only files inside the repository or your memory folder can be changed."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The file's absolute path"},
            "old_string": {"type": "string", "description": "The exact text to replace"},
            "new_string": {"type": "string", "description": "The text to put in its place"},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence, not just one (default false)",
            },
        },
        "required": ["file_path", "old_string", "new_string"],
    },
)


class FileToolError(Exception):
    """A write or edit that can't happen. The message goes back to the model as the tool's
    result, so it names the path and the reason, and never any of the file's contents.
    """


class FileAccess(BaseModel):
    """Where the file tools may write, for one session. Make it with file_access().

    Every path here is already resolved. check_path() never resolves them again: if a
    command swaps the workspace for a symlink mid-session, writes still go only where the
    session started.
    """

    workspace: Path
    memory_dir: Path | None  # None: no memory writes (evals, --no-memory, --docker)
    deny_read: list[Path]


class Change(BaseModel):
    """One planned write, not on disk yet."""

    path: Path  # resolved: the file that apply() will write
    in_memory: bool  # inside the memory folder, which Claude Code writes without asking
    before: str | None  # the file's text now, or None when it doesn't exist
    after: str  # the file's text once applied


def file_access(workspace: Path, memory_dir: Path | None, deny_read: Sequence[Path]) -> FileAccess:
    """A FileAccess with workspace, memory_dir and every deny_read path resolved.

    The CLI calls this once, at session start, after ensure_memory_dir().
    """
    return FileAccess(
        workspace=workspace.resolve(),
        memory_dir=memory_dir.resolve() if memory_dir is not None else None,
        deny_read=[denied.resolve() for denied in deny_read],
    )


def is_denied(path: Path, deny_read: Sequence[Path]) -> bool:
    """True when `path` is one of the deny_read paths or inside one. Both are resolved here
    (symlinks followed), so the loader can pass a memory file's path as it finds it.

    Compare the way a Mac disk compares names: case doesn't count (`.SSH` is `.ssh`), and
    neither does Unicode form (an accented letter as one code point or two). Python's own
    comparisons, `==` and is_relative_to(), count both. Compare these keys instead:

        unicodedata.normalize("NFD", str(p)).casefold()

    one folder at a time: `/a/.secrets` denies `/a/.secrets` and `/a/.secrets/k`, but not
    `/a/.secrets-notes`. Matching too much only refuses more, so this is safe on a disk that
    does tell case apart.
    """
    k = _key(path)
    return any(k == _key(denied) or k.startswith(_key(denied) + "/") for denied in deny_read)


def _key(path: Path) -> str:
    return unicodedata.normalize("NFD", str(path.resolve())).casefold()


def check_path(file_path: str, access: FileAccess) -> tuple[Path, bool]:
    """The resolved file a write to `file_path` would change, and True when it is inside
    the memory folder. Raises FileToolError when:

    - `file_path` isn't absolute
    - its last part is ".." or nothing (as in "/")
    - it is a symlink, or a folder
    - is_denied(target, access.deny_read)
    - it isn't strictly inside access.memory_dir or access.workspace

    Resolve only the folder that holds it: path.parent.resolve() / path.name. The folder
    may not exist yet. Resolving the whole path would follow a symlink in the last place,
    and that symlink is refused instead.

    "Strictly inside" means the root is one of target.parents: the root itself is never a
    file this tool writes. Check the memory folder first.
    """
    path = Path(file_path)
    if not path.is_absolute():
        raise FileToolError(f"{file_path} is not an absolute path")
    if path.name in ("", ".."):
        raise FileToolError(f"{file_path} does not name a file")

    target = path.parent.resolve() / path.name
    if target.is_symlink():
        raise FileToolError(f"{target} is a symlink: write to the file it points to")
    if target.is_dir():
        raise FileToolError(f"{target} is a folder, not a file")
    if is_denied(target, access.deny_read):
        raise FileToolError(f"{target} is on the deny list: it can't be read or written")

    if access.memory_dir is not None and access.memory_dir in target.parents:
        return target, True
    if access.workspace in target.parents:
        return target, False
    raise FileToolError(f"{target} is outside the repository and the memory folder")


def read_text(path: Path) -> str | None:
    """The UTF-8 text of `path`, or None when it doesn't exist.

    Open it with os.open(path, os.O_RDONLY | os.O_NOFOLLOW), so a symlink that appeared
    there after check_path() is refused, not followed. Raise FileToolError for a symlink
    (OSError with errno ELOOP), a folder, or bytes that aren't UTF-8.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise _open_error(path, error) from None

    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise FileToolError(f"{path} is not a regular file")
        with open(fd, "rb", closefd=False) as file:
            data = file.read()
    except OSError as error:
        raise FileToolError(f"can't read {path}: {error.strerror}") from None
    finally:
        os.close(fd)

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise FileToolError(f"{path} is not UTF-8 text") from None


def _open_error(path: Path, error: OSError) -> FileToolError:
    """The FileToolError for an os.open() that failed, naming the path and never the file."""
    if error.errno == errno.ELOOP:
        return FileToolError(f"{path} is a symlink: nothing was read or written")
    return FileToolError(f"can't open {path}: {error.strerror}")


def plan_write(file_path: str, content: str, access: FileAccess) -> Change:
    """The Change for writing `content` to `file_path`. Writes nothing.

    check_path, then read_text for `before` (None for a new file).
    """
    target, in_memory = check_path(file_path, access)
    return Change(path=target, in_memory=in_memory, before=read_text(target), after=content)


def plan_edit(
    file_path: str,
    old_string: str,
    new_string: str,
    access: FileAccess,
    *,
    replace_all: bool = False,
) -> Change:
    """The Change for replacing `old_string` with `new_string` in `file_path`. Writes nothing.

    Raise FileToolError when:

    - old_string is empty, or the same as new_string
    - the file doesn't exist ("use write to create it")
    - old_string isn't in the file
    - old_string occurs n > 1 times and replace_all is False. Say
      f"old_string occurs {n} times in {path}", and what to do about it.

    With replace_all, replace every occurrence. Without it, the one.
    """
    if not old_string:
        raise FileToolError("old_string is empty: use write to replace a whole file")
    if old_string == new_string:
        raise FileToolError("old_string and new_string are the same: nothing would change")

    target, in_memory = check_path(file_path, access)
    before = read_text(target)
    if before is None:
        raise FileToolError(f"{target} does not exist: use write to create it")

    count = before.count(old_string)
    if count == 0:
        raise FileToolError(f"old_string is not in {target}")
    if count > 1 and not replace_all:
        raise FileToolError(
            f"old_string occurs {count} times in {target}: include more of the text around "
            "it to make it unique, or set replace_all to replace every occurrence"
        )

    after = before.replace(old_string, new_string)
    return Change(path=target, in_memory=in_memory, before=before, after=after)


def diff(change: Change) -> str:
    """The change as a unified diff, for the approval prompt (difflib.unified_diff).

    The "from" file is change.path, or "/dev/null" for a new file. The "to" file is
    change.path. Lines keep their endings, and a last line without one gets "\n" in the diff,
    so two lines never run together. An unchanged file gives "".
    """
    old_lines = [] if change.before is None else change.before.splitlines(keepends=True)
    new_lines = change.after.splitlines(keepends=True)
    from_file = "/dev/null" if change.before is None else str(change.path)

    lines = difflib.unified_diff(old_lines, new_lines, fromfile=from_file, tofile=str(change.path))
    return "".join(line if line.endswith("\n") else line + "\n" for line in lines)


def apply(change: Change) -> str:
    """Write change.after to change.path, and return the text the model sees:
    f"created {change.path}" for a new file, f"updated {change.path}" otherwise.

    First check that change.path.parent.resolve() is still change.path.parent. On the host,
    the person reads the diff before saying yes, which can take minutes, and a command left
    running in the background could swap a folder on the way for a symlink meanwhile. If it
    changed, raise FileToolError and write nothing.

    Then make missing folders (mkdir with parents). Open the file with
    os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644), so a symlink
    put there after planning is refused. Turn any OSError into FileToolError, naming the path.
    """
    folder = change.path.parent
    if folder.resolve() != folder:
        raise FileToolError(
            f"{change.path} was not written: a folder on the way changed since it was checked"
        )

    try:
        folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(change.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    except OSError as error:
        raise _open_error(change.path, error) from None

    try:
        with os.fdopen(fd, "wb") as file:
            file.write(change.after.encode("utf-8"))
    except OSError as error:
        raise FileToolError(f"can't write {change.path}: {error.strerror}") from None

    return f"created {change.path}" if change.before is None else f"updated {change.path}"
