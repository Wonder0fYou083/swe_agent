"""The CLI's approval prompt, driven by scripted answers instead of a keyboard."""

import pytest

from swe_agent.cli.approve import (
    DIFF_QUESTION,
    NO_CHANGE,
    NOTE_QUESTION,
    QUESTION,
    TerminalApprover,
    format_command,
)
from swe_agent.tools.approvals import Decision

DIFF = "--- /repo/app.py\n+++ /repo/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
NEW_FILE = "--- /dev/null\n+++ /repo/notes.md\n@@ -0,0 +1 @@\n+hi\n"


class Keyboard:
    """Answers each question from a script, in order; None in the script is Ctrl-D."""

    def __init__(self, *answers: str | None) -> None:
        self.answers = list(answers)
        self.questions: list[str] = []
        self.shown: list[str] = []

    def ask(self, question: str) -> str:
        self.questions.append(question)
        assert self.answers, f"asked {question!r}, but the script has no answer left"
        answer = self.answers.pop(0)
        if answer is None:
            raise EOFError
        return answer

    def show(self, text: str) -> None:
        self.shown.append(text)


def _approver(keyboard: Keyboard) -> TerminalApprover:
    return TerminalApprover(ask=keyboard.ask, show=keyboard.show)


@pytest.mark.parametrize("answer", ["y", "yes", "Y", " y "])
def test_yes_runs_the_command(answer: str) -> None:
    keyboard = Keyboard(answer)

    assert _approver(keyboard)("rm -rf build") == Decision(approved=True)
    assert keyboard.shown == ["$ rm -rf build"]  # the command is shown before the question
    assert keyboard.questions == [QUESTION]


def test_no_asks_for_a_note_for_the_model() -> None:
    keyboard = Keyboard("n", "use make clean instead")

    decision = _approver(keyboard)("rm -rf build")

    assert decision == Decision(approved=False, note="use make clean instead")
    assert keyboard.questions == [QUESTION, NOTE_QUESTION]


def test_an_empty_note_is_no_note() -> None:
    assert _approver(Keyboard("no", "  "))("rm x") == Decision(approved=False, note=None)


def test_always_allows_the_same_command_text_for_the_rest_of_the_session() -> None:
    keyboard = Keyboard("a", "n", "")
    approve = _approver(keyboard)

    assert approve("make test") == Decision(approved=True)
    assert approve("make test") == Decision(approved=True)  # not asked again
    assert approve("make test ") == Decision(approved=False)  # other text: asked
    assert keyboard.questions == [QUESTION, QUESTION, NOTE_QUESTION]


def test_a_new_approver_remembers_nothing() -> None:
    _approver(Keyboard("always"))("make test")
    keyboard = Keyboard("y")

    _approver(keyboard)("make test")

    assert keyboard.questions == [QUESTION]


def test_anything_else_asks_again() -> None:
    keyboard = Keyboard("", "maybe", "y")

    assert _approver(keyboard)("touch x") == Decision(approved=True)
    assert keyboard.questions == [QUESTION, QUESTION, QUESTION]


def test_ctrl_d_answers_no() -> None:
    assert _approver(Keyboard(None))("touch x") == Decision(approved=False)


def test_ctrl_d_at_the_note_still_declines() -> None:
    assert _approver(Keyboard("n", None))("touch x") == Decision(approved=False, note=None)


def test_ctrl_c_is_not_an_answer() -> None:
    def interrupted(question: str) -> str:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        TerminalApprover(ask=interrupted, show=lambda text: None)("touch x")


def test_a_multi_line_command_is_shown_whole() -> None:
    command = "cat > a.py <<'EOF'\nprint(1)\nEOF"

    assert format_command(command) == "$ cat > a.py <<'EOF'\n  print(1)\n  EOF"


# --- file changes from write and edit: shown as a diff, answered y or n ---


@pytest.mark.parametrize("diff", [DIFF, NEW_FILE])
def test_a_file_change_shows_its_diff_and_asks_to_apply_it(diff: str) -> None:
    keyboard = Keyboard("y")

    assert _approver(keyboard)(diff) == Decision(approved=True)
    assert keyboard.shown == [diff.rstrip("\n")]  # no "$ ", no last empty line
    assert keyboard.questions == [DIFF_QUESTION]


def test_no_to_a_file_change_asks_for_a_note() -> None:
    keyboard = Keyboard("n", "keep x at 1")

    assert _approver(keyboard)(DIFF) == Decision(approved=False, note="keep x at 1")
    assert keyboard.questions == [DIFF_QUESTION, NOTE_QUESTION]


def test_always_is_not_an_answer_to_a_file_change() -> None:
    keyboard = Keyboard("a", "y", "y")
    approve = _approver(keyboard)

    assert approve(DIFF) == Decision(approved=True)
    assert approve(DIFF) == Decision(approved=True)  # asked again: nothing was remembered
    assert keyboard.questions == [DIFF_QUESTION, DIFF_QUESTION, DIFF_QUESTION]


def test_a_write_that_changes_nothing_says_so() -> None:
    keyboard = Keyboard("y")

    assert _approver(keyboard)("") == Decision(approved=True)
    assert keyboard.shown == [NO_CHANGE]
    assert keyboard.questions == [DIFF_QUESTION]


def test_ctrl_d_declines_a_file_change() -> None:
    assert _approver(Keyboard(None))(DIFF) == Decision(approved=False)
