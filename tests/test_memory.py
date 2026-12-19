"""Phase 6, PR 1: load AGENTS.md and the memory index. Copy to tests/test_memory.py.

Every test uses pytest's tmp_path as the agent's home and as the projects: nothing reads the
real ~/.swe-agent, and nothing calls a model. The tests marked `needs_git` make small local
git repos, with the user's git config turned off; they skip when git is not installed.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from swe_agent.memory.loader import (
    AGENTS_FILE,
    CUT_NOTE,
    INDEX_FILE,
    INDEX_NOTE,
    MAX_INDEX_BYTES,
    MAX_INDEX_LINES,
    MemoryBlock,
    UnsafeFileError,
    cut_index,
    ensure_memory_dir,
    instruction_files,
    load_memory,
    memory_dir,
    project_root,
    project_slug,
    quote,
)

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(autouse=True)
def _plain_git(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """git ignores the user's config, and never looks for a repo above tmp_path."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """The agent's home folder. It does not exist until a test writes into it."""
    return tmp_path / "agent-home"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A project folder. It is not a git repo unless the test runs make_repo on it."""
    path = tmp_path / "repo"
    path.mkdir()
    return path


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def make_repo(path: Path) -> Path:
    """`path` as a git repo with one empty commit, so worktrees can be added."""
    git(path, "init", "-q")
    who = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    git(path, *who, "commit", "-q", "--allow-empty", "-m", "start")
    return path


def load(home: Path, cwd: Path) -> MemoryBlock:
    return load_memory(home, cwd, deny_read=[])


NOTHING = MemoryBlock(text="", files=[])


# --- project_slug -------------------------------------------------------------------------


def test_slug_matches_claude_code() -> None:
    assert project_slug(Path("/Users/me/Projects/swe_agent")) == "-Users-me-Projects-swe-agent"


def test_slug_turns_dots_and_spaces_into_dashes() -> None:
    assert project_slug(Path("/srv/my repo/v1.2")) == "-srv-my-repo-v1-2"


def test_slug_keeps_letters_digits_and_dashes() -> None:
    assert project_slug(Path("/srv/Repo-2")) == "-srv-Repo-2"


def test_slug_replaces_non_ascii_letters() -> None:
    assert project_slug(Path("/srv/café")) == "-srv-caf-"


def test_slug_resolves_the_path(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert project_slug(repo / ".." / "repo") == project_slug(repo)
    monkeypatch.chdir(repo)
    assert project_slug(Path()) == project_slug(repo)


# --- project_root -------------------------------------------------------------------------


def test_root_outside_a_git_repo_is_the_folder_itself(repo: Path) -> None:
    sub = repo / "src"
    sub.mkdir()
    assert project_root(sub) == sub.resolve()


@needs_git
def test_root_of_a_repo(repo: Path) -> None:
    make_repo(repo)
    assert project_root(repo) == repo.resolve()


@needs_git
def test_root_from_a_subfolder_is_the_repo(repo: Path) -> None:
    make_repo(repo)
    sub = repo / "src" / "pkg"
    sub.mkdir(parents=True)
    assert project_root(sub) == repo.resolve()


@needs_git
def test_root_of_a_worktree_is_the_main_checkout(repo: Path, tmp_path: Path) -> None:
    make_repo(repo)
    worktree = tmp_path / "repo-wt"
    git(repo, "worktree", "add", "-q", str(worktree))
    assert project_root(worktree) == repo.resolve()


@needs_git
def test_root_when_the_git_folder_lives_elsewhere(tmp_path: Path) -> None:
    # A submodule looks like this: its .git is a file that points into another folder.
    sub = tmp_path / "sub"
    (tmp_path / "gitdirs").mkdir()  # git creates the last folder, not the ones above it
    git(tmp_path, "init", "-q", "--separate-git-dir", str(tmp_path / "gitdirs" / "sub"), str(sub))
    (sub / "src").mkdir()
    assert project_root(sub / "src") == sub.resolve()


@needs_git
def test_root_when_git_is_not_installed(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_repo(repo)
    sub = repo / "src"
    sub.mkdir()
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))  # no git on PATH
    assert project_root(sub) == sub.resolve()


# --- memory_dir, ensure_memory_dir --------------------------------------------------------


def test_memory_dir_layout(home: Path, repo: Path) -> None:
    assert memory_dir(home, repo) == home / "projects" / project_slug(repo) / "memory"


@needs_git
def test_subfolders_share_the_memory_dir(home: Path, repo: Path) -> None:
    make_repo(repo)
    (repo / "src").mkdir()
    assert memory_dir(home, repo / "src") == memory_dir(home, repo)


@needs_git
def test_worktrees_share_the_memory_dir(home: Path, repo: Path, tmp_path: Path) -> None:
    make_repo(repo)
    worktree = tmp_path / "repo-wt"
    git(repo, "worktree", "add", "-q", str(worktree))
    assert memory_dir(home, worktree) == memory_dir(home, repo)


def test_memory_dir_creates_nothing(home: Path, repo: Path) -> None:
    memory_dir(home, repo)
    assert not home.exists()


def test_ensure_memory_dir_creates_it_and_its_parents(home: Path, repo: Path) -> None:
    path = ensure_memory_dir(home, repo)
    assert path == memory_dir(home, repo)
    assert path.is_dir()


def test_ensure_memory_dir_twice_is_fine(home: Path, repo: Path) -> None:
    ensure_memory_dir(home, repo)
    write(memory_dir(home, repo) / "style.md", "tabs\n")
    ensure_memory_dir(home, repo)
    assert (memory_dir(home, repo) / "style.md").read_text(encoding="utf-8") == "tabs\n"


# --- instruction_files --------------------------------------------------------------------


def test_instruction_files_order(home: Path, repo: Path) -> None:
    start = (repo / "src").resolve()
    start.mkdir()
    paths = instruction_files(home, start)
    assert paths[0] == home / AGENTS_FILE
    folders = [path.parent for path in paths[1:]]
    assert all(path.name == AGENTS_FILE for path in paths)
    assert folders[0].parent == Path("/")  # the top folder, just below /
    assert folders[-1] == start  # the start folder comes last
    assert folders == [*reversed(start.parents[:-1]), start]  # every folder in between


def test_instruction_files_skip_the_filesystem_root(home: Path, repo: Path) -> None:
    assert Path("/") / AGENTS_FILE not in instruction_files(home, repo)


def test_instruction_files_resolve_the_start_folder(home: Path, repo: Path) -> None:
    assert instruction_files(home, repo / ".." / "repo") == instruction_files(home, repo)


def test_instruction_files_list_each_path_once(home: Path) -> None:
    start = home / "work"
    start.mkdir(parents=True)
    paths = instruction_files(home, start)
    assert paths.count(home / AGENTS_FILE) == 1
    assert len(paths) == len(set(paths))


# --- cut_index, quote ---------------------------------------------------------------------


def test_cut_index_keeps_a_short_index() -> None:
    assert cut_index("a\nb") == ("a\nb", False)


def test_cut_index_keeps_exactly_the_line_limit() -> None:
    text = "\n".join(f"- line {i}" for i in range(MAX_INDEX_LINES))
    assert cut_index(text) == (text, False)


def test_cut_index_drops_lines_past_the_line_limit() -> None:
    lines = [f"- line {i}" for i in range(MAX_INDEX_LINES + 50)]
    kept, cut = cut_index("\n".join(lines))
    assert cut
    assert kept.splitlines() == lines[:MAX_INDEX_LINES]


def test_cut_index_drops_lines_past_the_byte_limit() -> None:
    lines = ["x" * 199] * 150  # 200 bytes per line, newline included: 30,000 in all
    kept, cut = cut_index("\n".join(lines))
    assert cut
    assert len(kept.splitlines()) == MAX_INDEX_BYTES // 200


def test_cut_index_counts_bytes_not_characters() -> None:
    lines = ["é" * 150] * 100  # é is 2 bytes in UTF-8: 301 bytes per line, newline included
    kept, cut = cut_index("\n".join(lines))
    assert cut
    assert len(kept.splitlines()) == MAX_INDEX_BYTES // 301


def test_quote_marks_every_line() -> None:
    assert quote("a\n\nb") == "> a\n>\n> b"


def test_quote_one_line() -> None:
    assert quote("- [Build](build.md) - make test") == "> - [Build](build.md) - make test"


# --- load_memory: what goes in -------------------------------------------------------------


def test_nothing_to_load(home: Path, repo: Path) -> None:
    assert load(home, repo) == NOTHING


def test_user_agents_md(home: Path, repo: Path) -> None:
    path = write(home / AGENTS_FILE, "Prefer small functions.\n")
    block = load(home, repo)
    assert block.files == [path]
    assert "Prefer small functions." in block.text
    assert str(path) in block.text


def test_agents_md_in_the_start_folder(home: Path, repo: Path) -> None:
    path = write(repo / AGENTS_FILE, "Run the tests with `make test`.\n")
    block = load(home, repo)
    assert block.files == [path]
    assert "Run the tests with `make test`." in block.text


def test_agents_md_above_the_start_folder_loads(home: Path, repo: Path) -> None:
    path = write(repo / AGENTS_FILE, "Run the tests with `make test`.\n")
    (repo / "src").mkdir()
    assert load(home, repo / "src").files == [path]


def test_agents_md_path_is_resolved(home: Path, repo: Path) -> None:
    path = write(repo / AGENTS_FILE, "Run the tests with `make test`.\n")
    assert load(home, repo / ".." / "repo").files == [path]


def test_index(home: Path, repo: Path) -> None:
    path = write(memory_dir(home, repo) / INDEX_FILE, "- [Build](build.md) - make test\n")
    block = load(home, repo)
    assert block.files == [path]
    assert "> - [Build](build.md) - make test" in block.text


@needs_git
def test_index_from_a_subfolder_is_the_repos(home: Path, repo: Path) -> None:
    make_repo(repo)
    (repo / "src").mkdir()
    path = write(memory_dir(home, repo) / INDEX_FILE, "- [Build](build.md) - make test\n")
    assert load(home, repo / "src").files == [path]


def test_order_is_user_then_top_down_then_index(home: Path, repo: Path) -> None:
    start = repo / "src"
    index = write(memory_dir(home, start) / INDEX_FILE, "- [D](d.md) - fourth\n")
    inner = write(start / AGENTS_FILE, "third\n")
    outer = write(repo / AGENTS_FILE, "second\n")
    user = write(home / AGENTS_FILE, "first\n")
    block = load(home, start)
    assert block.files == [user, outer, inner, index]
    positions = [block.text.index(word) for word in ("first", "second", "third", "fourth")]
    assert positions == sorted(positions)


def test_labels(home: Path, repo: Path) -> None:
    write(home / AGENTS_FILE, "first\n")
    write(repo / AGENTS_FILE, "second\n")
    write(memory_dir(home, repo) / INDEX_FILE, "- [C](c.md) - third\n")
    text = load(home, repo).text
    assert "(the user's instructions, for every project):" in text
    assert "(project instructions):" in text
    assert "(your memory index for this project, saved in earlier sessions):" in text


def test_sections_are_separated_by_a_blank_line(home: Path, repo: Path) -> None:
    write(home / AGENTS_FILE, "first\n")
    write(repo / AGENTS_FILE, "second\n")
    assert "first\n\nContents of " in load(home, repo).text


def test_text_has_no_surrounding_whitespace(home: Path, repo: Path) -> None:
    write(home / AGENTS_FILE, "\n\nPrefer small functions.\n\n\n")
    text = load(home, repo).text
    assert text == text.strip()
    assert text.endswith("Prefer small functions.")


def test_a_long_index_is_cut_and_says_so(home: Path, repo: Path) -> None:
    lines = [f"- [M{i}](m{i}.md) - note {i}" for i in range(MAX_INDEX_LINES + 1)]
    write(memory_dir(home, repo) / INDEX_FILE, "\n".join(lines) + "\n")
    text = load(home, repo).text
    assert f"> {lines[MAX_INDEX_LINES - 1]}" in text
    assert lines[MAX_INDEX_LINES] not in text
    assert text.endswith(f"\n\n{CUT_NOTE}")


def test_a_short_index_has_no_cut_note(home: Path, repo: Path) -> None:
    write(memory_dir(home, repo) / INDEX_FILE, "- [Build](build.md) - make test\n")
    assert CUT_NOTE not in load(home, repo).text


# --- load_memory: what stays out ----------------------------------------------------------


@pytest.mark.parametrize("blank", ["", "\n", "  \n\t\n"])
def test_blank_files_are_skipped(home: Path, repo: Path, blank: str) -> None:
    write(home / AGENTS_FILE, blank)
    write(repo / AGENTS_FILE, blank)
    write(memory_dir(home, repo) / INDEX_FILE, blank)
    assert load(home, repo) == NOTHING


def test_agents_md_below_the_start_folder_stays_out(home: Path, repo: Path) -> None:
    write(repo / "src" / AGENTS_FILE, "only for src\n")
    assert load(home, repo) == NOTHING


def test_memory_files_stay_on_disk(home: Path, repo: Path) -> None:
    folder = memory_dir(home, repo)
    write(folder / INDEX_FILE, "- [Build](build.md) - how to build\n")
    write(folder / "build.md", "The build needs FLAG_ONLY_IN_THE_FILE.\n")
    assert "FLAG_ONLY_IN_THE_FILE" not in load(home, repo).text


def test_another_projects_index_stays_out(home: Path, repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    write(memory_dir(home, other) / INDEX_FILE, "- [Other](other.md) - not this project\n")
    assert load(home, repo) == NOTHING


def test_load_memory_creates_nothing(home: Path, repo: Path) -> None:
    load(home, repo)
    assert not home.exists()


# --- load_memory: data, not orders ---------------------------------------------------------


def test_every_index_line_is_quoted(home: Path, repo: Path) -> None:
    write(
        memory_dir(home, repo) / INDEX_FILE,
        "- [Build](build.md) - make test\n\n- [Style](style.md) - tabs\n",
    )
    lines = load(home, repo).text.splitlines()
    index_lines = [line for line in lines if ".md) - " in line]
    assert len(index_lines) == 2
    assert all(line.startswith("> ") for line in index_lines)


def test_index_says_it_is_not_instructions(home: Path, repo: Path) -> None:
    write(memory_dir(home, repo) / INDEX_FILE, "- [Build](build.md) - make test\n")
    assert INDEX_NOTE in load(home, repo).text


def test_agents_md_is_not_quoted(home: Path, repo: Path) -> None:
    write(home / AGENTS_FILE, "Prefer small functions.\n")
    text = load(home, repo).text
    assert "\nPrefer small functions." in text
    assert "> Prefer" not in text
    assert INDEX_NOTE not in text


# --- load_memory: secrets the sandbox denies ----------------------------------------------


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    """A stand-in for ~/.swe-agent/env: a file on the sandbox's deny list."""
    return write(tmp_path / "secrets" / "env", "FAKE_KEY=not-a-real-key\n")


def test_agents_md_linked_to_a_secret_is_refused(home: Path, repo: Path, secret: Path) -> None:
    (repo / AGENTS_FILE).symlink_to(secret)
    with pytest.raises(UnsafeFileError):
        load_memory(home, repo, deny_read=[secret])


def test_a_link_into_a_denied_folder_is_refused(home: Path, repo: Path, secret: Path) -> None:
    (repo / AGENTS_FILE).symlink_to(secret)
    with pytest.raises(UnsafeFileError):
        load_memory(home, repo, deny_read=[secret.parent])


def test_index_linked_to_a_secret_is_refused(home: Path, repo: Path, secret: Path) -> None:
    ensure_memory_dir(home, repo)
    (memory_dir(home, repo) / INDEX_FILE).symlink_to(secret)
    with pytest.raises(UnsafeFileError):
        load_memory(home, repo, deny_read=[secret])


def test_memory_folder_linked_into_secrets_is_refused(home: Path, repo: Path, secret: Path) -> None:
    write(secret.parent / INDEX_FILE, "- [Key](env) - the key\n")
    folder = memory_dir(home, repo)
    folder.parent.mkdir(parents=True)
    folder.symlink_to(secret.parent)
    with pytest.raises(UnsafeFileError):
        load_memory(home, repo, deny_read=[secret.parent])


def test_the_secret_is_not_in_the_error(home: Path, repo: Path, secret: Path) -> None:
    (repo / AGENTS_FILE).symlink_to(secret)
    with pytest.raises(UnsafeFileError) as error:
        load_memory(home, repo, deny_read=[secret])
    assert "FAKE_KEY" not in str(error.value)


def test_a_link_to_an_allowed_file_loads(home: Path, repo: Path, tmp_path: Path) -> None:
    shared = write(tmp_path / "dotfiles" / "agents.md", "Shared rules.\n")
    (repo / AGENTS_FILE).symlink_to(shared)
    block = load_memory(home, repo, deny_read=[tmp_path / "secrets"])
    assert block.files == [repo / AGENTS_FILE]
    assert "Shared rules." in block.text


def test_a_missing_file_in_a_denied_folder_is_fine(home: Path, tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    start = locked / "project"
    start.mkdir(parents=True)
    assert load_memory(home, start, deny_read=[locked]) == NOTHING


# --- load_memory: errors ------------------------------------------------------------------


def test_a_file_that_is_not_utf8_raises(home: Path, repo: Path) -> None:
    (repo / AGENTS_FILE).write_bytes(b"\xff\xfe broken")
    with pytest.raises(UnicodeDecodeError):
        load(home, repo)
