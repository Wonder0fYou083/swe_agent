"""The loader's deny check compares names the way a Mac disk does.

The default macOS disk ignores case, so a link to ~/.SWE-AGENT/ENV opens ~/.swe-agent/env.
Seatbelt refuses that read inside the sandbox, but the loader reads outside it, so it has to
refuse it too. The tests skip on a disk that tells case apart, where the link leads nowhere.
"""

from pathlib import Path

import pytest

from swe_agent.memory.loader import AGENTS_FILE, load_memory
from swe_agent.memory.types import UnsafeFileError

FAKE_KEY = "FAKE_KEY=not-a-real-key\n"


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    """A stand-in for ~/.swe-agent/env, in a folder of its own."""
    (tmp_path / "secrets").mkdir()
    path = tmp_path / "secrets" / "env"
    path.write_text(FAKE_KEY)
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def disk_ignores_case(folder: Path) -> bool:
    (folder / "case-probe").write_text("")
    return (folder / "CASE-PROBE").exists()


@pytest.mark.parametrize("deny", ["the file", "its folder"])
def test_a_link_to_a_secret_spelled_in_other_case_is_refused(
    tmp_path: Path, repo: Path, secret: Path, deny: str
) -> None:
    if not disk_ignores_case(tmp_path):
        pytest.skip("this disk tells upper and lower case apart")
    (repo / AGENTS_FILE).symlink_to(tmp_path / "SECRETS" / "ENV")
    deny_read = [secret] if deny == "the file" else [secret.parent]

    with pytest.raises(UnsafeFileError) as error:
        load_memory(tmp_path / "agent-home", repo, deny_read=deny_read)

    assert "FAKE_KEY" not in str(error.value)


def test_a_denied_name_does_not_deny_a_longer_name(tmp_path: Path, repo: Path) -> None:
    """A fix that compares strings must still compare folder by folder."""
    notes = tmp_path / "secrets-notes" / "agents.md"
    notes.parent.mkdir()
    notes.write_text("Shared rules.\n")
    (repo / AGENTS_FILE).symlink_to(notes)

    block = load_memory(tmp_path / "agent-home", repo, deny_read=[tmp_path / "secrets"])

    assert "Shared rules." in block.text
