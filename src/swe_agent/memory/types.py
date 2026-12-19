"""Types for memory: what load_memory returns, and the error it raises for a secret path."""

from pathlib import Path

from pydantic import BaseModel


class UnsafeFileError(Exception):
    """A memory file leads to a path the sandbox keeps secret, for example through a symlink.

    Not MemoryError: that name is Python's own, for running out of RAM.
    """


class MemoryBlock(BaseModel):
    """What load_memory found: the text for the system prompt, and the files it came from."""

    text: str
    files: list[Path]
