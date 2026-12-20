"""The terminal prompt that asks before a command runs or a file changes: the CLI's Approver."""

from collections.abc import Callable

import typer

from swe_agent.tools.approvals import Decision

QUESTION = "Run it? [y]es, [n]o, [a]lways in this session: "
DIFF_QUESTION = "Apply it? [y]es, [n]o: "
NOTE_QUESTION = "Note for the agent (Enter for none): "
NO_CHANGE = "(a write that changes nothing)"


class TerminalApprover:
    """Asks at the terminal before each command that isn't read-only, and before each repo
    write by the file tools.

    A command shows as `$ command`. y runs it. n doesn't, and asks for a note the model will
    see. a runs it and allows the same command text for the rest of the session, without
    asking again: the exact text only, never a pattern, and nothing is saved after the
    session.

    A file change shows as its diff, and only y and n answer it: the same diff hardly ever
    comes twice, and allowing every edit is not offered. Ctrl-D answers no. Ctrl-C is left
    alone: it ends the session as it does anywhere else.
    """

    def __init__(
        self,
        ask: Callable[[str], str] = input,
        show: Callable[[str], None] = typer.echo,
    ) -> None:
        self.ask = ask
        self.show = show
        self.always: set[str] = set()

    def __call__(self, text: str) -> Decision:
        if text in self.always:
            return Decision(approved=True)
        change = is_file_change(text)
        self.show(format_diff(text) if change else format_command(text))
        while True:
            try:
                answer = self.ask(DIFF_QUESTION if change else QUESTION).strip().lower()
            except EOFError:
                self.show("")
                return Decision(approved=False)
            if answer in ("y", "yes"):
                return Decision(approved=True)
            if answer in ("a", "always") and not change:
                self.always.add(text)
                return Decision(approved=True)
            if answer in ("n", "no"):
                return Decision(approved=False, note=self._note())

    def _note(self) -> str | None:
        try:
            note = self.ask(NOTE_QUESTION).strip()
        except EOFError:
            self.show("")
            return None
        return note or None


def is_file_change(text: str) -> bool:
    """True for what the write and edit tools ask with: a unified diff, whose first line
    starts with `--- `, or "" for a write that changes nothing. No real command looks like
    either. (An empty command would, and shows as a write that changes nothing.)"""
    return text == "" or text.startswith("--- ")


def format_diff(diff: str) -> str:
    """The diff as the user reads it before answering, without its last line break."""
    return diff.rstrip("\n") or NO_CHANGE


def format_command(command: str) -> str:
    """The command as the user reads it before answering: `$ ` and each line indented."""
    first, *rest = command.splitlines() or [""]
    return "\n".join([f"$ {first}", *(f"  {line}" for line in rest)])
