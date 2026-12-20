"""The write and edit tools: path checks, planning, the diff, and writing.

Every test works in pytest's tmp_path: a workspace, an agent home (conftest.py points
SWE_AGENT_HOME at tmp_path / "agent-home") with this project's memory folder, and files
outside both that no write may reach. Nothing calls a model or starts a sandbox.
"""

import os
import unicodedata
from pathlib import Path

import pytest

from swe_agent.memory.loader import ensure_memory_dir
from swe_agent.tools.files import (
    EDIT_SPEC,
    WRITE_SPEC,
    Change,
    FileAccess,
    FileToolError,
    apply,
    check_path,
    diff,
    file_access,
    is_denied,
    plan_edit,
    plan_write,
    read_text,
)

OWNER_RULES = "Prefer small functions.\n"
SECRET_VALUE = "sk-this-key-must-not-leak"
OUTSIDE_TEXT = "a file outside the workspace\n"


@pytest.fixture
def home() -> Path:
    """The agent home, with the two files a write must never reach."""
    home = Path(os.environ["SWE_AGENT_HOME"])
    home.mkdir()
    (home / "AGENTS.md").write_text(OWNER_RULES)
    (home / "env").write_text(f"ANTHROPIC_API_KEY={SECRET_VALUE}\n")
    return home


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "app.py").write_text("x = 1\n")
    (tmp_path / "outside.txt").write_text(OUTSIDE_TEXT)
    return workspace


@pytest.fixture
def mem(home: Path, ws: Path) -> Path:
    return ensure_memory_dir(home, ws)


@pytest.fixture
def access(home: Path, ws: Path, mem: Path) -> FileAccess:
    return file_access(ws, mem, [home / "env", ws / ".secrets"])


def refused(file_path: Path | str, access: FileAccess) -> str:
    """check_path's error message for a path it must refuse."""
    with pytest.raises(FileToolError) as error:
        check_path(str(file_path), access)
    return str(error.value)


# --- The tool specs ---


def test_the_specs_name_the_tools_and_their_fields() -> None:
    assert WRITE_SPEC.name == "write"
    assert WRITE_SPEC.input_schema["required"] == ["file_path", "content"]
    assert EDIT_SPEC.name == "edit"
    assert EDIT_SPEC.input_schema["required"] == ["file_path", "old_string", "new_string"]
    assert EDIT_SPEC.input_schema["properties"]["replace_all"]["type"] == "boolean"


# --- file_access ---


def test_file_access_resolves_every_path(tmp_path: Path, ws: Path, mem: Path) -> None:
    for name, target in (("ws-link", ws), ("mem-link", mem), ("deny-link", tmp_path)):
        (tmp_path / name).symlink_to(target)

    access = file_access(
        tmp_path / "ws-link", tmp_path / "mem-link", [tmp_path / "deny-link" / "missing"]
    )

    assert access.workspace == ws.resolve()
    assert access.memory_dir == mem.resolve()
    assert access.deny_read == [(tmp_path / "missing").resolve()]


def test_file_access_without_a_memory_folder(ws: Path) -> None:
    assert file_access(ws, None, []).memory_dir is None


# --- is_denied: compared the way a Mac disk compares names ---


def test_a_denied_path_and_everything_inside_it_are_denied() -> None:
    deny = [Path("/u/.ssh"), Path("/u/.netrc")]

    assert is_denied(Path("/u/.ssh"), deny)
    assert is_denied(Path("/u/.ssh/id_ed25519"), deny)
    assert is_denied(Path("/u/.netrc"), deny)
    assert not is_denied(Path("/u/notes.md"), deny)
    assert not is_denied(Path("/u"), deny)  # the folder above is not inside


def test_a_denied_name_is_not_a_prefix_of_other_names() -> None:
    deny = [Path("/u/.secrets")]

    assert not is_denied(Path("/u/.secrets-notes.md"), deny)
    assert not is_denied(Path("/u/.secretsx/k"), deny)


def test_case_does_not_count() -> None:
    """The default macOS disk ignores case: ~/.SSH/id_ed25519 is the file in ~/.ssh."""
    deny = [Path("/u/.ssh"), Path("/u/.swe-agent/env")]

    assert is_denied(Path("/u/.SSH/id_ed25519"), deny)
    assert is_denied(Path("/U/.Ssh"), deny)
    assert is_denied(Path("/u/.SWE-AGENT/ENV"), deny)


def test_unicode_form_does_not_count() -> None:
    """é as one code point (NFC) or as e plus an accent (NFD) names the same file on macOS."""
    composed = unicodedata.normalize("NFC", "/u/café/.secrets")
    decomposed = unicodedata.normalize("NFD", "/u/café/.secrets")
    assert composed != decomposed

    assert is_denied(Path(decomposed) / "k", [Path(composed)])
    assert is_denied(Path(composed) / "k", [Path(decomposed)])


# --- check_path: where a write may go ---


def test_a_file_in_the_workspace_is_allowed(ws: Path, access: FileAccess) -> None:
    assert check_path(str(ws / "src" / "app.py"), access) == ((ws / "src" / "app.py"), False)
    assert check_path(str(ws / "new" / "deep" / "x.md"), access) == (
        ws / "new" / "deep" / "x.md",
        False,
    )


def test_a_file_in_the_memory_folder_is_allowed_and_marked(mem: Path, access: FileAccess) -> None:
    assert check_path(str(mem / "MEMORY.md"), access) == (mem / "MEMORY.md", True)
    assert check_path(str(mem / "topic" / "build.md"), access) == (mem / "topic" / "build.md", True)


@pytest.mark.parametrize("file_path", ["notes.md", "./notes.md", "src/app.py", "~/notes.md"])
def test_a_relative_path_is_refused(access: FileAccess, file_path: str) -> None:
    assert "absolute" in refused(file_path, access)


def test_a_path_outside_both_roots_is_refused(tmp_path: Path, access: FileAccess) -> None:
    refused(tmp_path / "outside.txt", access)
    refused(tmp_path / "elsewhere" / "new.txt", access)


def test_a_folder_that_only_shares_the_workspace_name_is_refused(
    tmp_path: Path, access: FileAccess
) -> None:
    refused(tmp_path / "workspace-other" / "x.txt", access)  # "/…/workspace" is its prefix


def test_dot_dot_is_followed_before_the_check(tmp_path: Path, ws: Path, access: FileAccess) -> None:
    refused(f"{ws}/../outside.txt", access)
    assert check_path(f"{ws}/src/../notes.md", access) == (ws / "notes.md", False)


@pytest.mark.parametrize("suffix", ["/src/..", "/new/..", "/.."])
def test_a_path_ending_in_dot_dot_is_refused(ws: Path, access: FileAccess, suffix: str) -> None:
    refused(f"{ws}{suffix}", access)


def test_the_roots_and_folders_are_not_files(ws: Path, mem: Path, access: FileAccess) -> None:
    refused(ws, access)
    refused(mem, access)
    refused(ws / "src", access)
    refused("/", access)


def test_the_memory_folder_itself_is_refused_before_it_exists(
    home: Path, ws: Path, tmp_path: Path
) -> None:
    """A write to the memory folder's own path would make a file where the folder goes."""
    not_made_yet = home / "projects" / "-later" / "memory"
    access = file_access(ws, not_made_yet, [])

    refused(not_made_yet, access)
    assert check_path(str(not_made_yet / "MEMORY.md"), access) == (
        not_made_yet.resolve() / "MEMORY.md",
        True,
    )


def test_without_a_memory_folder_memory_paths_are_refused(ws: Path, mem: Path) -> None:
    refused(mem / "MEMORY.md", file_access(ws, None, []))


@pytest.mark.parametrize("name", ["AGENTS.md", "env", "new-file"])
def test_the_agent_home_next_to_memory_is_refused(
    home: Path, access: FileAccess, name: str
) -> None:
    refused(home / name, access)


def test_the_folders_around_the_memory_folder_are_refused(
    home: Path, ws: Path, mem: Path, tmp_path: Path, access: FileAccess
) -> None:
    other = ensure_memory_dir(home, tmp_path / "other-project")

    refused(mem.parent / "x.md", access)  # projects/<slug>/
    refused(home / "projects" / "x.md", access)
    refused(other / "MEMORY.md", access)


# --- check_path: symlinks ---


def test_a_symlink_in_the_last_place_is_refused(
    tmp_path: Path, ws: Path, access: FileAccess
) -> None:
    (ws / "out-link").symlink_to(tmp_path / "outside.txt")
    (ws / "in-link").symlink_to(ws / "src" / "app.py")  # even one that stays inside

    assert "symlink" in refused(ws / "out-link", access)
    assert "symlink" in refused(ws / "in-link", access)


def test_a_symlinked_folder_that_leads_out_is_refused(
    tmp_path: Path, ws: Path, access: FileAccess
) -> None:
    (tmp_path / "elsewhere").mkdir()
    (ws / "out").symlink_to(tmp_path / "elsewhere")

    refused(ws / "out" / "new.txt", access)


def test_a_symlinked_folder_that_stays_inside_is_followed(ws: Path, access: FileAccess) -> None:
    (ws / "alias").symlink_to(ws / "src")

    assert check_path(str(ws / "alias" / "new.py"), access) == (ws / "src" / "new.py", False)


def test_a_workspace_swapped_for_a_symlink_mid_session_is_refused(
    tmp_path: Path, ws: Path, access: FileAccess
) -> None:
    """Under Seatbelt, `rm -rf <workspace> && ln -s ~ <workspace>` is allowed: subpath covers
    the workspace itself. The roots were resolved at session start, so writes still go only
    to the folder the session started in.
    """
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir()
    (fake_home / ".zshrc").write_text("# shell config\n")
    ws.rename(tmp_path / "workspace-moved")
    ws.symlink_to(fake_home)

    refused(ws / ".zshrc", access)


def test_a_memory_folder_swapped_for_a_symlink_mid_session_is_refused(
    home: Path, mem: Path, access: FileAccess
) -> None:
    mem.rmdir()
    mem.symlink_to(home)

    refused(mem / "AGENTS.md", access)


# --- check_path: the deny list ---


def test_denied_paths_inside_the_workspace_are_refused(tmp_path: Path) -> None:
    """Started from the home folder, the workspace holds ~/.ssh and ~/.netrc."""
    start = tmp_path / "home-as-workspace"
    (start / ".ssh").mkdir(parents=True)
    (start / ".ssh" / "id_ed25519").write_text(SECRET_VALUE)
    access = file_access(start, None, [start / ".ssh", start / ".netrc"])

    refused(start / ".ssh" / "id_ed25519", access)
    refused(start / ".ssh" / "new", access)
    refused(start / ".netrc", access)
    assert check_path(str(start / "notes.md"), access)[0] == start.resolve() / "notes.md"


def test_a_denied_folder_spelled_in_other_case_is_refused(tmp_path: Path) -> None:
    start = tmp_path / "home-as-workspace"
    (start / ".ssh").mkdir(parents=True)
    (start / ".ssh" / "id_ed25519").write_text(SECRET_VALUE)
    access = file_access(start, None, [start / ".ssh", start / ".netrc"])

    refused(start / ".SSH" / "id_ed25519", access)
    refused(start / ".NETRC", access)
    with pytest.raises(FileToolError) as error:
        plan_edit(str(start / ".Ssh" / "id_ed25519"), SECRET_VALUE, "x", access)
    assert SECRET_VALUE not in str(error.value)


def test_a_symlinked_folder_into_a_denied_folder_is_refused(ws: Path, access: FileAccess) -> None:
    (ws / ".secrets").mkdir()
    (ws / "door").symlink_to(ws / ".secrets")

    refused(ws / "door" / "key", access)


# --- read_text ---


def test_reading_a_missing_file_gives_none(ws: Path) -> None:
    assert read_text(ws / "missing.md") is None


def test_reading_refuses_a_symlink_that_appeared_after_the_check(
    home: Path, ws: Path, access: FileAccess
) -> None:
    """check_path refuses symlinks, but one can appear between the check and the read."""
    path, _ = check_path(str(ws / "notes.md"), access)
    path.symlink_to(home / "env")

    with pytest.raises(FileToolError) as error:
        read_text(path)

    assert SECRET_VALUE not in str(error.value)


# --- plan_write ---


def test_planning_a_new_file(ws: Path, mem: Path, access: FileAccess) -> None:
    change = plan_write(str(mem / "build.md"), "run make test\n", access)

    assert change == Change(
        path=mem / "build.md", in_memory=True, before=None, after="run make test\n"
    )
    assert not (mem / "build.md").exists()  # planning writes nothing


def test_planning_over_an_existing_file_keeps_its_old_text(ws: Path, access: FileAccess) -> None:
    change = plan_write(str(ws / "src" / "app.py"), "x = 2\n", access)

    assert change.before == "x = 1\n"
    assert change.after == "x = 2\n"
    assert not change.in_memory
    assert (ws / "src" / "app.py").read_text() == "x = 1\n"


def test_planning_over_a_file_that_is_not_utf8_is_refused(ws: Path, access: FileAccess) -> None:
    (ws / "blob.bin").write_bytes(b"\xff\xfe\x00binary")

    with pytest.raises(FileToolError, match=r"blob\.bin"):
        plan_write(str(ws / "blob.bin"), "text", access)


def test_planning_a_write_checks_the_path(tmp_path: Path, access: FileAccess) -> None:
    with pytest.raises(FileToolError):
        plan_write(str(tmp_path / "outside.txt"), "evil", access)


# --- plan_edit ---


def test_editing_one_occurrence(ws: Path, access: FileAccess) -> None:
    change = plan_edit(str(ws / "src" / "app.py"), "x = 1", "x = 42", access)

    assert change.before == "x = 1\n"
    assert change.after == "x = 42\n"
    assert (ws / "src" / "app.py").read_text() == "x = 1\n"  # planning writes nothing


def test_editing_text_that_is_not_there_is_refused_without_quoting_the_file(
    ws: Path, access: FileAccess
) -> None:
    (ws / "config.py").write_text(f"KEY = '{SECRET_VALUE}'\n")

    with pytest.raises(FileToolError) as error:
        plan_edit(str(ws / "config.py"), "missing text", "new", access)

    assert "config.py" in str(error.value)
    assert SECRET_VALUE not in str(error.value)


def test_editing_text_that_occurs_three_times(ws: Path, access: FileAccess) -> None:
    (ws / "a.txt").write_text("a\na\na\n")

    with pytest.raises(FileToolError, match="3 times"):
        plan_edit(str(ws / "a.txt"), "a", "b", access)

    assert plan_edit(str(ws / "a.txt"), "a", "b", access, replace_all=True).after == "b\nb\nb\n"


@pytest.mark.parametrize(("old", "new"), [("", "y"), ("x = 1", "x = 1")])
def test_an_empty_or_unchanged_old_string_is_refused(
    ws: Path, access: FileAccess, old: str, new: str
) -> None:
    with pytest.raises(FileToolError):
        plan_edit(str(ws / "src" / "app.py"), old, new, access)


def test_editing_a_file_that_does_not_exist_is_refused(ws: Path, access: FileAccess) -> None:
    with pytest.raises(FileToolError, match="write"):
        plan_edit(str(ws / "new.py"), "a", "b", access)


def test_editing_a_denied_file_never_reads_it(ws: Path, home: Path, access: FileAccess) -> None:
    (ws / ".secrets").mkdir()
    (ws / ".secrets" / "key").write_text(SECRET_VALUE)
    (ws / "key-link").symlink_to(home / "env")

    for path in (ws / ".secrets" / "key", ws / "key-link"):
        with pytest.raises(FileToolError) as error:
            plan_edit(str(path), SECRET_VALUE, "x", access)
        assert SECRET_VALUE not in str(error.value)


# --- diff ---


def test_the_diff_of_a_new_file(mem: Path, access: FileAccess) -> None:
    text = diff(plan_write(str(mem / "build.md"), "line one\nline two\n", access))

    assert "/dev/null" in text
    assert str(mem / "build.md") in text
    assert "+line one\n" in text
    assert "+line two\n" in text


def test_the_diff_of_an_edit(ws: Path, access: FileAccess) -> None:
    text = diff(plan_edit(str(ws / "src" / "app.py"), "x = 1", "x = 42", access))

    assert str(ws / "src" / "app.py") in text
    assert "-x = 1\n" in text
    assert "+x = 42\n" in text


def test_a_last_line_without_a_line_break_does_not_run_into_the_next(
    ws: Path, access: FileAccess
) -> None:
    (ws / "short.txt").write_text("a\nb")

    text = diff(plan_write(str(ws / "short.txt"), "a\nc", access))

    assert "-b\n" in text
    assert "+c\n" in text


def test_an_unchanged_file_has_an_empty_diff(ws: Path, access: FileAccess) -> None:
    assert diff(plan_write(str(ws / "src" / "app.py"), "x = 1\n", access)) == ""


# --- apply ---


def test_applying_a_new_file_makes_its_folders(mem: Path, access: FileAccess) -> None:
    change = plan_write(str(mem / "topic" / "build.md"), "run make test\n", access)

    assert apply(change) == f"created {mem / 'topic' / 'build.md'}"
    assert (mem / "topic" / "build.md").read_text() == "run make test\n"


def test_applying_an_edit(ws: Path, access: FileAccess) -> None:
    change = plan_edit(str(ws / "src" / "app.py"), "x = 1", "x = 42", access)

    assert apply(change) == f"updated {ws / 'src' / 'app.py'}"
    assert (ws / "src" / "app.py").read_text() == "x = 42\n"


def test_a_folder_swapped_for_a_symlink_while_waiting_for_approval_is_refused(
    tmp_path: Path, ws: Path, access: FileAccess
) -> None:
    """On the host, the person reads the diff before saying yes. O_NOFOLLOW guards only the
    file's own name, so apply checks the folders on the way again.
    """
    change = plan_write(str(ws / "src" / "notes.md"), "evil\n", access)
    (tmp_path / "elsewhere").mkdir()
    (ws / "src").rename(ws / "src-moved")
    (ws / "src").symlink_to(tmp_path / "elsewhere")

    with pytest.raises(FileToolError, match=r"notes\.md"):
        apply(change)

    assert not (tmp_path / "elsewhere" / "notes.md").exists()


def test_a_symlink_put_in_place_after_planning_is_refused(
    tmp_path: Path, ws: Path, access: FileAccess
) -> None:
    """A command left running in the background could swap the file between plan and apply."""
    change = plan_write(str(ws / "notes.md"), "evil\n", access)
    (ws / "notes.md").symlink_to(tmp_path / "outside.txt")

    with pytest.raises(FileToolError, match=r"notes\.md"):
        apply(change)

    assert (tmp_path / "outside.txt").read_text() == OUTSIDE_TEXT
