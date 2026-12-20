"""The `swe-agent` command: `run` for one task, `chat` for many in one conversation, or bare
`swe-agent` for the start page and then chat."""

import functools
import os
import subprocess
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from swe_agent import __version__
from swe_agent.cli.approve import TerminalApprover
from swe_agent.cli.splash import PosixTerminal, run_splash
from swe_agent.core.agent import Agent, RunCommand, RunResult
from swe_agent.memory.loader import ensure_memory_dir, load_memory, memory_dir
from swe_agent.memory.types import UnsafeFileError
from swe_agent.models.anthropic import AnthropicModel
from swe_agent.models.base import Model
from swe_agent.models.openai import DEFAULT_BASE_URL, OpenAIModel
from swe_agent.models.pricing import UnknownModelError
from swe_agent.telemetry.trace import Budgets, StepRecord
from swe_agent.tools.approvals import Approver
from swe_agent.tools.bash import (
    DENY_READ_IN_HOME,
    SANDBOX_EXEC,
    SANDBOX_IMAGE,
    run_bash,
    run_bash_in_sandbox,
    run_bash_in_seatbelt,
)
from swe_agent.tools.files import FileAccess, file_access

# Prompts live inside the package (src/swe_agent/prompts/), so an installed copy has them
# too. The file name is also the prompt version recorded in the trace, so the two cannot
# drift apart. The v1 host and Seatbelt prompts (bash only) stay for the evals.
HOST_SYSTEM_PROMPT = "system_host_v2"  # the default: this Mac, BSD tools, bash, write, edit
SEATBELT_SYSTEM_PROMPT = "system_seatbelt_v2"  # --sandbox: this Mac, under Seatbelt
DOCKER_SYSTEM_PROMPT = "system_v2"  # --docker: Linux, GNU tools, no network, /workspace, bash
# `chat`: the same three, except that a reply ends the turn and the person answers next.
CHAT_HOST_SYSTEM_PROMPT = "chat_host_v2"
CHAT_SEATBELT_SYSTEM_PROMPT = "chat_seatbelt_v2"
CHAT_DOCKER_SYSTEM_PROMPT = "chat_v1"
# Added after the system prompt when the agent has a memory folder: how to save a memory.
MEMORY_PROMPT = "memory_v1"
# Filled in when the prompt is built. str.replace, not str.format: prompts hold braces.
REPO_TOKEN = "{repo}"
MEMORY_DIR_TOKEN = "{memory_dir}"

SANDBOX_BUILD = f"docker build -t {SANDBOX_IMAGE} -f docker/sandbox.Dockerfile docker/"

# The per-user folder: an optional `env` file with the API key, and `runs/` for trajectories.
HOME_ENV = "SWE_AGENT_HOME"
API_KEY = "ANTHROPIC_API_KEY"


class Where(StrEnum):
    """Where each bash command runs."""

    host = "host"  # directly on this machine
    seatbelt = "seatbelt"  # --sandbox: on this Mac, under sandbox-exec
    docker = "docker"  # --docker: in a fresh container


PROMPTS = {
    (Where.host, False): HOST_SYSTEM_PROMPT,
    (Where.seatbelt, False): SEATBELT_SYSTEM_PROMPT,
    (Where.docker, False): DOCKER_SYSTEM_PROMPT,
    (Where.host, True): CHAT_HOST_SYSTEM_PROMPT,
    (Where.seatbelt, True): CHAT_SEATBELT_SYSTEM_PROMPT,
    (Where.docker, True): CHAT_DOCKER_SYSTEM_PROMPT,
}


class Provider(StrEnum):
    anthropic = "anthropic"
    openai = "openai"  # anything that speaks OpenAI's /chat/completions


# Every key is read, and so removed from the environment, on every run (see read_api_key).
API_KEYS = {Provider.anthropic: API_KEY, Provider.openai: "OPENAI_API_KEY"}
DEFAULT_MODELS = {Provider.anthropic: "claude-haiku-5-5"}

OBSERVATION_LINES = 5  # lines of each command's output shown per step

# Each model's context window, in tokens: only sizes checked against the provider's docs. A
# model not listed shows its token count with no percentage and never warns.
CONTEXT_WINDOWS = {
    "claude-haiku-5-5": 1_000_000,
    "claude-sonnet-5-5": 1_000_000,
    "claude-opus-5-5": 1_000_000,
    "claude-fable-5-2": 1_000_000,
}

CHAT_HINT = "Type a task and press Enter. exit, quit or Ctrl-D ends the session."
CHAT_EXIT = ("exit", "quit")

app = typer.Typer(help="A model-agnostic, terminal-first software-engineering agent.")


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"swe-agent {__version__}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """A model-agnostic, terminal-first software-engineering agent.

    With no command, it opens the start page and then a chat session.
    """
    if ctx.invoked_subcommand is None:
        start(ctx)


def start(ctx: typer.Context) -> None:
    """Bare `swe-agent`: the start page, then a chat session with `chat`'s defaults.

    Anywhere but an interactive terminal it prints the help and exits 2, as it always has.
    """
    if not is_interactive():
        typer.echo(ctx.get_help())
        raise typer.Exit(code=2)
    preflight()
    try:
        go = run_splash(PosixTerminal(), title=f"swe-agent {__version__}")
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None
    if not go:
        raise typer.Exit(code=0)
    chat()


def is_interactive() -> bool:
    """True when a person is at the keyboard: stdin and stdout are a real terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"


def preflight() -> None:
    """The checks `chat` makes with its defaults, made before the start page, not after it.

    The key is looked up without being removed from the environment: `chat` reads it later.
    The defaults run commands on this machine, so there is no sandbox to check.
    """
    if not (os.environ.get(API_KEY) or read_env_file(agent_home() / "env").get(API_KEY)):
        _fail(_missing_key(API_KEY))


# Options `run` and `chat` share. Typer reads each command's signature, so the two commands
# name these types instead of repeating them. The budgets differ in their help text only.
CwdOption = Annotated[
    Path, typer.Option(help="Repository to work in.", exists=True, file_okay=False)
]
ProviderOption = Annotated[
    Provider, typer.Option(help="Which API to call. openai covers any compatible server.")
]
ModelOption = Annotated[
    str | None,
    typer.Option(help="Model name. Default: claude-haiku-5-5 for anthropic; required for openai."),
]
BaseUrlOption = Annotated[
    str | None,
    typer.Option(help="API base URL, e.g. http://localhost:11434/v1 for a local server."),
]
ReasoningEffortOption = Annotated[
    str | None,
    typer.Option(
        help="openai: sent as reasoning_effort. Some OpenAI models need none to use tools."
    ),
]
RunsDirOption = Annotated[
    Path | None,
    typer.Option(help="Where trajectories are written. Default: ~/.swe-agent/runs."),
]
NoCacheOption = Annotated[
    bool, typer.Option("--no-cache", help="Turn off automatic prompt caching (anthropic).")
]
StreamOption = Annotated[
    bool,
    typer.Option(
        "--stream", help="Stream responses and record the time to first token (anthropic)."
    ),
]
SandboxOption = Annotated[
    bool,
    typer.Option(
        "--sandbox/--no-sandbox",
        help="Run each command on this Mac under Seatbelt, without asking: no network, and only "
        "--cwd and a temporary folder are writable. Default: commands run directly on this "
        "machine.",
    ),
]
DockerOption = Annotated[
    bool,
    typer.Option(
        "--docker",
        help="Run each command in a fresh Docker container, without asking: Linux, no network, "
        "and only --cwd is writable. Needs the swe-agent-sandbox image.",
    ),
]
YesOption = Annotated[
    bool,
    typer.Option(
        "--yes",
        "-y",
        help="Run every command without asking. Default: ask before any command that isn't "
        "read-only, unless --sandbox or --docker is on.",
    ),
]
NoMemoryOption = Annotated[
    bool,
    typer.Option(
        "--no-memory",
        help="Load no AGENTS.md and no memory index, and give the agent no memory folder. "
        "Default: both are loaded at the start, and the agent can save memories.",
    ),
]


@app.command()
def run(
    task: Annotated[str, typer.Argument(help='What to do, e.g. "make the tests pass".')],
    cwd: CwdOption = Path("."),
    provider: ProviderOption = Provider.anthropic,
    model: ModelOption = None,
    base_url: BaseUrlOption = None,
    reasoning_effort: ReasoningEffortOption = None,
    max_steps: Annotated[int, typer.Option(help="Stop after this many model calls.")] = 30,
    max_cost: Annotated[
        float, typer.Option(help="Stop once the run has cost this, in USD.")
    ] = 0.25,
    max_time: Annotated[float, typer.Option(help="Stop after this many seconds.")] = 600.0,
    runs_dir: RunsDirOption = None,
    no_cache: NoCacheOption = False,
    stream: StreamOption = False,
    sandbox: SandboxOption = False,
    docker: DockerOption = False,
    yes: YesOption = False,
    no_memory: NoMemoryOption = False,
) -> None:
    """Run the agent on the task until it finishes or a budget runs out."""
    with session_tmp_dir() as tmp_dir:
        agent = build_agent(
            cwd=cwd,
            provider=provider,
            model=model,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            budgets=Budgets(max_steps=max_steps, max_cost_usd=max_cost, max_wall_time_s=max_time),
            runs_dir=runs_dir,
            no_cache=no_cache,
            stream=stream,
            where=_where(sandbox=sandbox, docker=docker),
            yes=yes,
            tmp_dir=tmp_dir,
            chat=False,
            memory=not no_memory,
        )
        result = agent.run(task)
    typer.echo(format_summary(result))
    raise typer.Exit(code=0 if result.stop == "submitted" else 1)


@app.command()
def chat(
    cwd: CwdOption = Path("."),
    provider: ProviderOption = Provider.anthropic,
    model: ModelOption = None,
    base_url: BaseUrlOption = None,
    reasoning_effort: ReasoningEffortOption = None,
    max_steps: Annotated[int, typer.Option(help="Stop a turn after this many model calls.")] = 30,
    max_cost: Annotated[
        float, typer.Option(help="Stop a turn once it has cost this, in USD.")
    ] = 0.25,
    max_time: Annotated[float, typer.Option(help="Stop a turn after this many seconds.")] = 600.0,
    runs_dir: RunsDirOption = None,
    no_cache: NoCacheOption = False,
    stream: StreamOption = False,
    sandbox: SandboxOption = False,
    docker: DockerOption = False,
    yes: YesOption = False,
    no_memory: NoMemoryOption = False,
) -> None:
    """Keep one conversation open: each task you type sees every task before it.

    The budgets count each turn on its own. exit, quit or Ctrl-D ends the session.
    """
    with session_tmp_dir() as tmp_dir:
        code = _chat(
            cwd=cwd,
            provider=provider,
            model=model,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            budgets=Budgets(max_steps=max_steps, max_cost_usd=max_cost, max_wall_time_s=max_time),
            runs_dir=runs_dir,
            no_cache=no_cache,
            stream=stream,
            where=_where(sandbox=sandbox, docker=docker),
            yes=yes,
            tmp_dir=tmp_dir,
            memory=not no_memory,
        )
    raise typer.Exit(code=code)


def _chat(
    *,
    cwd: Path,
    provider: Provider,
    model: str | None,
    base_url: str | None,
    reasoning_effort: str | None,
    budgets: Budgets,
    runs_dir: Path | None,
    no_cache: bool,
    stream: bool,
    where: Where,
    yes: bool,
    tmp_dir: Path,
    memory: bool,
) -> int:
    """The chat session itself; returns the exit code."""
    agent = build_agent(
        cwd=cwd,
        provider=provider,
        model=model,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
        budgets=budgets,
        runs_dir=runs_dir,
        no_cache=no_cache,
        stream=stream,
        where=where,
        yes=yes,
        tmp_dir=tmp_dir,
        chat=True,
        memory=memory,
    )
    typer.echo(CHAT_HINT)
    code = 0
    with agent.session() as session:
        try:
            while (text := read_task()) is not None:
                result = session.send(text)
                typer.echo(format_turn(result, turn=session.turns, session_cost=session.cost_usd))
        except KeyboardInterrupt:  # Ctrl-C ends the whole session; the with block closes it
            typer.echo()
            code = 130
    if session.turns and session.trajectory is not None:
        typer.echo(f"trajectory: {session.trajectory}")
    return code


def read_task() -> str | None:
    """The next task typed at the `> ` prompt, or None for exit, quit or Ctrl-D.

    Plain input(), not typer.prompt: Click turns Ctrl-D and Ctrl-C into "Aborted!".
    """
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            typer.echo()
            return None
        if text in CHAT_EXIT:
            return None
        if text:
            return text


def build_agent(
    *,
    cwd: Path,
    provider: Provider,
    model: str | None,
    base_url: str | None,
    reasoning_effort: str | None,
    budgets: Budgets,
    runs_dir: Path | None,
    no_cache: bool,
    stream: bool,
    where: Where,
    yes: bool,
    tmp_dir: Path,
    chat: bool,
    memory: bool,
) -> Agent:
    """Everything `run` and `chat` check and build before the first task.

    Exits 1 with a message on a missing key, an unknown model, an unreadable prompt, a
    sandbox that cannot start, no terminal to ask in, or memory that can't be loaded safely.
    Each step is printed as it ends. `tmp_dir` is the session's temporary folder, used by
    Seatbelt; the caller removes it. With `memory`, AGENTS.md and the memory index go into
    the system prompt, and the agent gets a memory folder (except under --docker).
    """
    # Read the keys here, never at import time: CI has no key, and --help must still work.
    keys = {name: read_api_key(name) for name in API_KEYS.values()}
    key_name = API_KEYS[provider]
    api_key = keys[key_name]
    # A local server given by --base-url usually needs no key.
    if not api_key and not (provider is Provider.openai and base_url):
        _fail(_missing_key(key_name))

    model = model or DEFAULT_MODELS.get(provider)
    if model is None:
        _fail(f"pass --model: there is no default model for --provider {provider}")

    prompt_version = PROMPTS[where, chat]
    try:
        system_prompt = load_system_prompt(prompt_version)
    except OSError as e:
        _fail(f"cannot read the system prompt: {e}")

    try:
        llm = build_model(
            provider,
            model,
            api_key,
            base_url=base_url,
            cache=not no_cache,
            reasoning_effort=reasoning_effort,
            stream=stream,
        )
    except UnknownModelError:
        _fail(f"no price for model {model!r}; add it to PRICES in models/pricing.py")

    if where is Where.docker and (problem := sandbox_problem()):
        _fail(f"{problem}. Build the image with `{SANDBOX_BUILD}`, or drop --docker.")
    if where is Where.seatbelt and (problem := seatbelt_problem()):
        _fail(f"{problem}. Drop --sandbox to run commands directly on this machine.")

    # Ask only on this machine. Seatbelt and Docker already keep a command off the network
    # and out of everything but --cwd (and Seatbelt's temporary folder), so they never ask.
    ask = not yes and where is Where.host
    # Asking needs a person at a terminal. Without one, stop now: not at the first command,
    # after the model has been paid for a step.
    if ask and not is_interactive():
        _fail(
            "commands need your approval, but there is no terminal to ask in. "
            "Pass --yes to run every command without asking."
        )
    approve: Approver | None = TerminalApprover() if ask else None

    # Memory is read and the memory folder made only now, once every check has passed.
    workspace = cwd.resolve()
    home = agent_home().resolve()
    # --docker has no file tools: its commands see the repo as /workspace, and write and edit
    # need the host path. So it gets no memory folder either, but it still loads memory.
    writes_files = where is not Where.docker
    folder = checked_memory_dir(home, workspace) if memory and writes_files else None
    files: FileAccess | None = file_access(workspace, folder, deny_read()) if writes_files else None
    system_prompt = full_system_prompt(
        system_prompt,
        workspace=workspace,
        memory_folder=folder,
        memory=read_memory(home, workspace) if memory else "",
    )

    context_window = CONTEXT_WINDOWS.get(model)
    cost_so_far = 0.0

    def print_step(step: StepRecord) -> None:
        nonlocal cost_so_far
        cost_so_far += step.cost_usd
        typer.echo(format_step(step, cost_so_far, context_window=context_window))

    return Agent(
        llm,
        cwd=workspace,
        system_prompt=system_prompt,
        prompt_version=prompt_version,
        budgets=budgets,
        # The default is under the user's home, so trajectories never land inside the
        # repository the agent is editing, whichever folder the command starts in.
        trajectory_dir=(runs_dir or agent_home() / "runs").resolve(),
        on_step=print_step,
        run_command=run_command_for(where, tmp_dir),
        context_window=context_window,
        approve=approve,
        files=files,
    )


def checked_memory_dir(home: Path, cwd: Path) -> Path:
    """This project's memory folder, made if it's missing. `home` is already resolved.

    Exits 1 if a symlink is on the way from the agent home to the folder. Memory writes never
    ask, and the file tools take the folder as resolved here: a link from it to the agent
    home would let them rewrite ~/.swe-agent/AGENTS.md without asking.
    """
    folder = memory_dir(home, cwd)
    if folder.resolve() != folder:
        _fail(
            f"the memory folder {folder} leads to {folder.resolve()} through a symlink. "
            "Remove the link, or pass --no-memory."
        )
    try:
        return ensure_memory_dir(home, cwd)
    except OSError as e:
        _fail(f"cannot make the memory folder: {e}")


def read_memory(home: Path, cwd: Path) -> str:
    """The AGENTS.md files and the memory index, as load_memory joins them for the prompt.

    Exits 1 if one leads to a path on the deny list, or can't be read. The message names the
    file at most, never what is in it.
    """
    try:
        return load_memory(home, cwd, deny_read=deny_read()).text
    except UnsafeFileError as e:
        _fail(f"{e}. Remove the link, or pass --no-memory.")
    except OSError as e:
        _fail(f"cannot read memory: {e}")
    except UnicodeDecodeError:
        _fail("cannot read memory: an AGENTS.md or MEMORY.md is not UTF-8 text")


def full_system_prompt(
    prompt: str, *, workspace: Path, memory_folder: Path | None, memory: str
) -> str:
    """The system prompt with the repo's path filled in, then how to save a memory (only
    with a memory folder), then the memory that was loaded. Built once, at session start, so
    the cached prefix stays the same for the whole session."""
    text = prompt.replace(REPO_TOKEN, str(workspace))
    how_to_save = ""
    if memory_folder is not None:
        how_to_save = load_system_prompt(MEMORY_PROMPT).replace(
            MEMORY_DIR_TOKEN, str(memory_folder)
        )
    for section in (how_to_save, memory):
        if section.strip():
            text = text.rstrip("\n") + "\n\n" + section.strip() + "\n"
    return text


def _where(*, sandbox: bool, docker: bool) -> Where:
    if sandbox and docker:
        _fail("pass --sandbox or --docker, not both")
    if sandbox:
        return Where.seatbelt
    return Where.docker if docker else Where.host


@contextmanager
def session_tmp_dir() -> Generator[Path]:
    """A temporary folder for one run or chat session, removed at the end.

    Under Seatbelt it is the only writable place besides --cwd, and HOME and TMPDIR point
    at it. Resolved, because Seatbelt matches real paths (/var is really /private/var).
    """
    with tempfile.TemporaryDirectory(prefix="swe-agent-") as tmp:
        yield Path(tmp).resolve()


def run_command_for(where: Where, tmp_dir: Path) -> RunCommand:
    """The function that runs each bash command."""
    if where is Where.docker:
        return run_bash_in_sandbox
    if where is Where.seatbelt:
        return functools.partial(run_bash_in_seatbelt, tmp_dir=tmp_dir, deny_read=deny_read())
    return run_bash


def deny_read() -> list[Path]:
    """The secrets no command may read under Seatbelt: a few folders in the home, and the
    agent's own env file, which can hold the API key."""
    return [Path.home() / name for name in DENY_READ_IN_HOME] + [agent_home() / "env"]


def seatbelt_problem() -> str | None:
    """Why --sandbox cannot start on this machine, or None when it can."""
    if sys.platform != "darwin":
        return "--sandbox needs macOS: it runs commands under Seatbelt (sandbox-exec)"
    if not Path(SANDBOX_EXEC).exists():
        return f"--sandbox needs {SANDBOX_EXEC}, and it is missing"
    return None


def build_model(
    provider: Provider,
    model: str,
    api_key: str,
    *,
    base_url: str | None,
    cache: bool,
    reasoning_effort: str | None = None,
    stream: bool = False,
) -> Model:
    """The adapter for `provider`. Raises UnknownModelError for a model with no price."""
    if provider is Provider.openai:
        return OpenAIModel(
            model,
            api_key,
            base_url=base_url or DEFAULT_BASE_URL,
            reasoning_effort=reasoning_effort,
        )
    if base_url is None:
        return AnthropicModel(model, api_key, cache=cache, stream=stream)
    return AnthropicModel(model, api_key, base_url=base_url, cache=cache, stream=stream)


def sandbox_problem() -> str | None:
    """Why --docker cannot start on this machine, or None when it can.

    One `docker image inspect` answers both questions: it fails when the daemon is down and
    when the image was never built. Checked once before the first model call, because the
    model would otherwise see exit code 125 on every command and could fix neither.
    """
    try:
        probe = subprocess.run(
            ["docker", "image", "inspect", SANDBOX_IMAGE],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except FileNotFoundError:
        return "--docker needs Docker, and the docker command is not installed"
    except subprocess.TimeoutExpired:
        return "--docker needs Docker, and the Docker daemon did not answer within 15 s"
    if probe.returncode != 0:
        lines = probe.stderr.strip().splitlines()
        detail = lines[0] if lines else f"exit code {probe.returncode}"
        return f"--docker needs Docker and the {SANDBOX_IMAGE} image ({detail})"
    return None


def load_system_prompt(name: str = HOST_SYSTEM_PROMPT) -> str:
    """The text of the packaged prompts/<name>.md."""
    return files("swe_agent").joinpath("prompts", f"{name}.md").read_text(encoding="utf-8")


def agent_home() -> Path:
    """The per-user folder: $SWE_AGENT_HOME if set, else ~/.swe-agent."""
    return Path(os.environ.get(HOME_ENV) or Path.home() / ".swe-agent")


def read_env_file(path: Path) -> dict[str, str]:
    """The KEY=VALUE lines of `path`, or {} if it cannot be read.

    Blank lines and # comments are skipped. A leading `export` and quotes around the
    value are dropped.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def read_api_key(name: str = API_KEY) -> str:
    """The key `name` from the environment, else from <home>/env. "" if neither has it.

    pop, not get: every bash command the agent runs inherits this process's environment,
    so an `env` call would otherwise copy the key into the history and the trajectory.
    """
    key = os.environ.pop(name, "")
    return key or read_env_file(agent_home() / "env").get(name, "")


def format_step(step: StepRecord, cost_so_far: float, *, context_window: int | None = None) -> str:
    """One step for the terminal: header, the model's text, each command and its output.

    The header also says how full the context is, and a warning follows it at 90% or more.
    """
    lines = [f"[step {step.step}] ${cost_so_far:.4f} so far{_context(step, context_window)}"]
    if (warning := context_warning(step.context_tokens, context_window)) is not None:
        lines.append(warning)
    if step.assistant.text.strip():
        lines.append(step.assistant.text.strip())
    if not step.appended:
        lines.append(f"(response dropped from history: stop_reason={step.stop_reason})")
    for tool in step.tools:
        lines.append(_tool_line(tool.tool_name, tool.command))
        if tool.timed_out:
            lines.append("  timed out")
        elif tool.exit_code is not None:
            lines.append(f"  exit {tool.exit_code}")
        output = _output_lines(tool.observation)
        lines += [f"  {line}" for line in output[:OBSERVATION_LINES]]
        if len(output) > OBSERVATION_LINES:
            lines.append(f"  ... {len(output) - OBSERVATION_LINES} more lines")
    return "\n".join(lines) + "\n"


def format_summary(result: RunResult) -> str:
    """The last lines of a run: how it stopped, how long it took, what it cost, where it went."""
    lines = [f"stopped: {result.stop} after {result.steps} steps, ${result.cost_usd:.4f}"]
    if result.error:
        lines.append(f"error: {result.error}")
    if result.trajectory is not None:
        lines.append(f"trajectory: {result.trajectory}")
    return "\n".join(lines)


def format_turn(result: RunResult, *, turn: int, session_cost: float) -> str:
    """The line after each chat turn: how it stopped, its steps, its cost and the session's."""
    steps = f"{result.steps} step" + ("" if result.steps == 1 else "s")
    lines = [
        f"[turn {turn}] {result.stop} · {steps} · ${result.cost_usd:.4f} this turn"
        f" · ${session_cost:.4f} session"
    ]
    if result.error:
        lines.append(f"error: {result.error}")
    return "\n".join(lines) + "\n"


def context_warning(tokens: int | None, window: int | None) -> str | None:
    """The warning for a context window 90% full or more; None below that or if unknown."""
    if tokens is None or window is None or tokens * 10 < window * 9:
        return None
    return (
        f"warning: context window {_percent(tokens, window)}% full "
        f"({format_tokens(tokens)} of {format_tokens(window)} tokens). "
        "Start a new session before it fills up."
    )


def format_tokens(n: int) -> str:
    """A token count, short: 850, 45.2K, 912.0K, 1M, 1.2M."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}".removesuffix(".0") + "M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _context(step: StepRecord, window: int | None) -> str:
    """The header's context part: ` · context 45.2K/1M (4%)`, or no window: ` · context 45.2K`."""
    if step.context_tokens is None:
        return ""
    if window is None:
        return f" · context {format_tokens(step.context_tokens)}"
    used = f"{format_tokens(step.context_tokens)}/{format_tokens(window)}"
    return f" · context {used} ({_percent(step.context_tokens, window)}%)"


def _percent(tokens: int, window: int) -> int:
    """Rounded down, so the header never reads 90% while the warning stays quiet."""
    return tokens * 100 // window


def _tool_line(tool_name: str, command: str) -> str:
    """The line that names a tool call: `$ make test` for a command, `edit /repo/app.py` for
    the file tools (their command is already the tool and the path), `$ (bash)` when a call
    could not run and has no command."""
    if tool_name in ("write", "edit") and command:
        return command
    return f"$ {command}" if command else f"$ ({tool_name})"


def _output_lines(observation: str) -> list[str]:
    """The command's output from an observation, without the status line and <output> tags."""
    body = observation.split("<output>\n", 1)[-1].rsplit("</output>", 1)[0]
    return body.rstrip("\n").splitlines()


def _missing_key(name: str) -> str:
    return f"{name} is not set. Export it, or put {name}=... in {agent_home() / 'env'}."


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)
