"""The terminal prompt that asks before a command runs: the CLI's Approver."""

from collections.abc import Callable

import typer

from swe_agent.tools.approvals import Decision

QUESTION = "Run it? [y]es, [n]o, [a]lways in this session: "
NOTE_QUESTION = "Note for the agent (Enter for none): "


class TerminalApprover:
    """Asks at the terminal before each command that isn't read-only.

    y runs the command. n doesn't, and asks for a note the model will see. a runs it and
    allows the same command text for the rest of the session, without asking again: the
    exact text only, never a pattern, and nothing is saved after the session. Ctrl-D answers
    no. Ctrl-C is left alone: it ends the session as it does anywhere else.
    """

    def __init__(
        self,
        ask: Callable[[str], str] = input,
        show: Callable[[str], None] = typer.echo,
    ) -> None:
        self.ask = ask
        self.show = show
        self.always: set[str] = set()

    def __call__(self, command: str) -> Decision:
        if command in self.always:
            return Decision(approved=True)
        self.show(format_command(command))
        while True:
            try:
                answer = self.ask(QUESTION).strip().lower()
            except EOFError:
                self.show("")
                return Decision(approved=False)
            if answer in ("y", "yes"):
                return Decision(approved=True)
            if answer in ("a", "always"):
                self.always.add(command)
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


def format_command(command: str) -> str:
    """The command as the user reads it before answering: `$ ` and each line indented."""
    first, *rest = command.splitlines() or [""]
    return "\n".join([f"$ {first}", *(f"  {line}" for line in rest)])
