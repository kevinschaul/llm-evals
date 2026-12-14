"""Helpers for evals that run external coding-agent CLIs in temp work dirs."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from typing import Optional

from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    get_model,
)
from inspect_ai.util import span
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import Solver, TaskState, Generate, solver
from inspect_ai.util import span


FENCE_CONFIG = Path(__file__).parent / "fence.json"
# Fixed so it can be listed in fence.json's allowLocalOutboundPorts; this means
# only one served-site eval can run at a time.
SITE_PORT = 8765


def _fence(cmd: list[str], state: TaskState) -> list[str]:
    """Wrap an agent command in the fence sandbox, using the eval's own fence
    config if its setup stored one, else the project's fence.json. Hosts in
    state.store["fence_extra_hosts"] (e.g. a local model server) are added to
    the allowed domains in a per-run copy of the config."""
    config = state.store.get("fence_config") or str(FENCE_CONFIG)
    work_dir = state.store.get("work_dir")
    run_dir = os.path.dirname(work_dir) if work_dir else None

    extra_hosts = state.store.get("fence_extra_hosts")
    if extra_hosts and run_dir:
        settings = json.loads(Path(config).read_text())
        network = settings.setdefault("network", {})
        network["allowedDomains"] = [*network.get("allowedDomains", []), *extra_hosts]
        config = os.path.join(run_dir, "fence-run.json")
        Path(config).write_text(json.dumps(settings))

    log_args = []
    if run_dir:
        log_path = os.path.join(run_dir, "fence.log")
        state.store.set("fence_log", log_path)
        log_args = ["-m", "--fence-log-file", log_path]
    return ["fence", *log_args, "--settings", config, "--", *cmd]


def _sandbox_reachable_url(url: str) -> tuple[str, str | None]:
    """The sandbox can't resolve mDNS names like box.local, so swap a
    non-loopback hostname for its IP. Returns the URL and the host the sandbox
    must be allowed to reach (None for loopback)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if host in ("localhost", "127.0.0.1", "::1"):
        return url, None
    try:
        host = socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
    except socket.gaierror:
        pass
    netloc = host + (f":{parts.port}" if parts.port else "")
    return urlunsplit(parts._replace(netloc=netloc)), host


async def run_sandboxed(
    state: TaskState, *cmd: str, timeout: float = 180
) -> tuple[int, str]:
    """Run a command in the work dir inside fence, e.g. to build the agent's
    output from a scorer. Returns (returncode, combined output)."""
    process = await asyncio.create_subprocess_exec(
        *_fence(list(cmd), state),
        cwd=state.store.get("work_dir"),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        return 124, f"timed out after {timeout}s"
    return process.returncode or 0, out.decode(errors="replace")


async def _run(*cmd: str, cwd: Optional[str] = None) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    return process.returncode or 0, stdout, stderr


async def git_init_commit(work_dir: str) -> None:
    """Initialize a throwaway git repo so cleanup can capture a diff."""
    git_id = (
        "-c",
        "user.email=eval@example.com",
        "-c",
        "user.name=eval",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "tag.gpgsign=false",
    )
    for cmd in (
        ("git", "init", "-q", "-b", "main"),
        ("git", *git_id, "add", "."),
        (
            "git",
            *git_id,
            "commit",
            "-q",
            "--allow-empty",
            "--no-gpg-sign",
            "-m",
            "initial",
        ),
    ):
        rc, out, err = await _run(*cmd, cwd=work_dir)
        if rc != 0:
            raise RuntimeError(
                f"git setup failed ({' '.join(cmd)}):\n{out.decode()}\n{err.decode()}"
            )


async def _record_base(state: TaskState, work_dir: str) -> None:
    rc, out, _ = await _run("git", "rev-parse", "HEAD", cwd=work_dir)
    if rc == 0:
        state.store.set("base_commit", out.decode().strip())


def clone_git_repo(url: str, commit: Optional[str] = None) -> Solver:
    @solver
    def setup() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            tmpdir = tempfile.mkdtemp(prefix="agentic-eval-")
            repo_path = os.path.join(tmpdir, "repo")
            async with span("clone_git_repo"):
                transcript().info(f"Cloning {url}")
                rc, out, err = await _run("git", "clone", url, "repo", cwd=tmpdir)
                if rc != 0:
                    raise RuntimeError(
                        f"git clone failed:\n{out.decode()}\n{err.decode()}"
                    )
                if commit:
                    transcript().info(f"Checking out {commit}")
                    rc, out, err = await _run("git", "checkout", commit, cwd=repo_path)
                    if rc != 0:
                        raise RuntimeError(
                            f"git checkout failed:\n{out.decode()}\n{err.decode()}"
                        )
            state.store.set("work_dir", repo_path)
            await _record_base(state, repo_path)
            transcript().info({"work_dir": repo_path})
            return state

        return solve

    return setup()


def copy_fixture(
    src_dir: str | Path, fence_config: str | Path | None = None
) -> Solver:
    src_path = Path(src_dir)

    @solver
    def setup() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            tmpdir = tempfile.mkdtemp(prefix="agentic-eval-")
            work_dir = os.path.join(tmpdir, "work")
            async with span("copy_fixture"):
                transcript().info(f"Copying fixture {src_path} -> {work_dir}")
                shutil.copytree(src_path, work_dir)
                await git_init_commit(work_dir)
            state.store.set("work_dir", work_dir)
            await _record_base(state, work_dir)
            if fence_config:
                state.store.set("fence_config", str(fence_config))
            transcript().info({"work_dir": work_dir})
            return state

        return solve

    return setup()


def serve_site(site_dir: str | Path) -> Solver:
    """Serve a static site and substitute its local URL into the prompt."""
    site_path = Path(site_dir)

    @solver
    def setup() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            if not site_path.exists():
                raise RuntimeError(f"site dir not found: {site_path}")
            return await _serve_site_dir(state, site_path)

        return solve

    return setup()


def serve_site_archive(archive_path: str | Path, site_dir: str = "site") -> Solver:
    archive = Path(archive_path)

    @solver
    def setup() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            if not archive.exists():
                raise RuntimeError(f"site archive not found: {archive}")
            tmpdir = tempfile.mkdtemp(prefix="agentic-eval-")
            with tarfile.open(archive) as tar:
                if sys.version_info >= (3, 12):
                    tar.extractall(tmpdir, filter="data")
                else:
                    tar.extractall(tmpdir)
            return await _serve_site_dir(state, Path(tmpdir, site_dir), tmpdir)

        return solve

    return setup()


async def _serve_site_dir(
    state: TaskState,
    site_path: Path,
    tmpdir: str | None = None,
) -> TaskState:
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="agentic-eval-")
    work_dir = os.path.join(tmpdir, "work")
    os.makedirs(work_dir)
    async with span("serve_site"):
        await git_init_commit(work_dir)
        port = SITE_PORT
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
            except OSError as e:
                raise RuntimeError(f"Port {port} is already in use: {e}") from e
        url = f"http://127.0.0.1:{port}/"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "http.server",
                str(port),
                "--bind",
                "127.0.0.1",
                "--directory",
                str(site_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 5
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"HTTP server exited before serving {site_path}")
            try:
                with urllib.request.urlopen(url, timeout=0.2):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    proc.kill()
                    proc.wait(timeout=1)
                    raise RuntimeError(f"Timed out waiting for HTTP server at {url}")
                await asyncio.sleep(0.05)
        transcript().info(f"Serving {site_path} at {url} (pid {proc.pid})")
    state.store.set("work_dir", work_dir)
    await _record_base(state, work_dir)
    state.store.set("server_pid", proc.pid)
    state._input = state.input_text.replace("{url}", url)
    return state


async def _stop_pid(pid: int) -> None:
    try:
        os.kill(pid, 15)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + 1
    while True:
        try:
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return
        if waited_pid:
            return
        if time.monotonic() >= deadline:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                return
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
            return
        await asyncio.sleep(0.05)


def _rm_tree(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


def capture_files(work_dir: str, names: list[str]) -> dict[str, str | None]:
    """Read named files (relative to work_dir) for use in a scorer.

    Call this from a scorer, not cleanup: cleanup runs after scoring
    (inspect-ai calls it once all solvers and scorers have finished for the
    sample), so work_dir is still live at score time but gone by cleanup.
    """
    captured = {}
    for name in names:
        path = Path(work_dir, name)
        captured[name] = path.read_text(errors="replace") if path.exists() else None
    return captured


def cleanup_workdir():
    """Stop any server and remove temp dirs. Runs after scoring, so scorers
    that need the agent's output must read state.store["work_dir"] directly
    (e.g. via capture_files) rather than relying on this to stash it first."""

    async def cleanup(state: TaskState) -> None:
        loop = asyncio.get_event_loop()

        pid = state.store.get("server_pid")
        if pid:
            await _stop_pid(pid)

        work_dir = state.store.get("work_dir")
        if work_dir and os.path.exists(work_dir):
            tmpdir = os.path.dirname(work_dir)
            await loop.run_in_executor(None, _rm_tree, tmpdir)

        pi_cfg_dir = state.store.get("pi_cfg_dir")
        if pi_cfg_dir:
            await loop.run_in_executor(None, _rm_tree, pi_cfg_dir)

    return cleanup


_DENIED = re.compile(r"\[fence:http\][^\n]*✗\s+\S+\s+\d+\s+(\S+)")


@scorer(metrics=[])
def blocked_requests() -> Scorer:
    """Lists the hosts the sandbox denied the agent, one per line as
    `host xN`, so you can tell whether a URL that should be valid was blocked."""

    async def score(state: TaskState, target: Target) -> Score:
        log_path = state.store.get("fence_log")
        counts: dict[str, int] = {}
        if log_path and os.path.exists(log_path):
            for host in _DENIED.findall(Path(log_path).read_text(errors="replace")):
                counts[host] = counts.get(host, 0) + 1
        lines = [f"{h} x{n}" for h, n in sorted(counts.items(), key=lambda kv: -kv[1])]
        return Score(value="C", explanation="\n".join(lines), metadata={"blocked": counts})

    return score


@scorer(metrics=[])
def git_diff() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        work_dir = state.store.get("work_dir")
        if not work_dir or not os.path.exists(work_dir):
            return Score(value="I", explanation="(work_dir missing at score time)")

        await _run("git", "add", "-N", ".", cwd=work_dir)
        base = state.store.get("base_commit")
        rc, out, err = await _run(
            "git", "diff", *([base] if base else []), cwd=work_dir
        )
        if rc != 0:
            return Score(
                value="I",
                explanation=f"(git diff failed: rc={rc}, stderr={err.decode(errors='replace')})",
            )
        return Score(value="C", explanation=out.decode(errors="replace"))

    return score


@solver
def require_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        raise RuntimeError(
            "No solver specified. Re-run with --solver claude_code, "
            "--solver codex, or --solver pi."
        )

    return solve


@solver
def claude_code() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        work_dir = state.store.get("work_dir")
        if not work_dir:
            raise RuntimeError("claude_code() requires a setup that sets work_dir")

        cmd = [
            "claude",
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            "--model",
            model.name,
        ]

        system_message = "\n\n".join(
            m.content for m in state.messages if m.role == "system"
        )
        if system_message:
            cmd.extend(["--append-system-prompt", system_message])
        cmd.append(state.input_text)

        env = os.environ.copy()
        # Default to the CLI's subscription login; set AGENTIC_USE_API_KEY=1 to
        # bill ANTHROPIC_API_KEY instead.
        if not os.environ.get("AGENTIC_USE_API_KEY"):
            env.pop("ANTHROPIC_API_KEY", None)
        for key in list(env.keys()):
            if key == "CLAUDECODE" or key.startswith("CLAUDE_CODE_"):
                del env[key]

        await _run_agent_cli(
            _fence(cmd, state),
            env=env,
            cwd=work_dir,
            state=state,
            parser=_parse_claude_event,
        )
        return state

    return solve


@solver
def codex() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        work_dir = state.store.get("work_dir")
        if not work_dir:
            raise RuntimeError("codex() requires a setup that sets work_dir")

        is_openrouter = type(model.api).__name__ == "OpenRouterAPI"
        cmd = [
            "codex",
            "exec",
            "--json",
            "--dangerously-bypass-approvals-and-sandbox",
            "--model",
            model.name,
        ]
        if is_openrouter:
            cmd += ["-c", "model_provider=openrouter"]
        cmd.append(state.input_text)

        env = os.environ.copy()
        if os.environ.get("AGENTIC_USE_API_KEY") and env.get("OPENAI_API_KEY"):
            env["CODEX_API_KEY"] = env["OPENAI_API_KEY"]

        await _run_agent_cli(
            _fence(cmd, state),
            env=env,
            cwd=work_dir,
            state=state,
            parser=_parse_codex_event,
        )
        return state

    return solve


def _llama_swap_input_modalities(base_url: str, model_id: str) -> list[str]:
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(
            f"{root}/upstream/{model_id}/v1/models", timeout=120
        ) as resp:
            data = json.load(resp)["data"]
        modalities = data[0]["architecture"]["input_modalities"]
        return [m for m in modalities if m in ("text", "image")] or ["text"]
    except Exception:
        return ["text"]


def _openrouter_input_modalities(model_id: str) -> list[str]:
    try:
        with urllib.request.urlopen(
            "https://openrouter.ai/api/v1/models", timeout=30
        ) as resp:
            for m in json.load(resp)["data"]:
                if m["id"] == model_id:
                    modalities = m["architecture"]["input_modalities"]
                    return [x for x in modalities if x in ("text", "image")]
    except Exception:
        pass
    return []


async def _run_agent_cli(cmd, env, cwd, state, parser) -> None:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        limit=10 * 1024 * 1024,
    )

    lookup: dict = {}
    stderr_lines: list[str] = []
    event_error_lines: list[str] = []

    async def read_stderr():
        while True:
            line = await process.stderr.readline()
            if not line:
                break
            decoded = line.decode().rstrip()
            stderr_lines.append(decoded)
            transcript().info(decoded, source="stderr")

    async def read_stdout():
        turn_span = None
        turns = 0
        try:
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                try:
                    event = json.loads(line.decode())
                except json.JSONDecodeError:
                    transcript().info(line.decode().rstrip())
                    continue
                kind = event.get("type")
                if kind == "turn_start":
                    if turn_span is not None:
                        await turn_span.__aexit__(None, None, None)
                    turns += 1
                    turn_span = span(f"turn {turns}")
                    await turn_span.__aenter__()
                    continue
                if kind != "message_update":
                    transcript().info(event)
                if kind == "turn_end" and turn_span is not None:
                    await turn_span.__aexit__(None, None, None)
                    turn_span = None
                if kind == "error":
                    message = event.get("message")
                    if message:
                        event_error_lines.append(str(message))
                elif kind == "turn.failed":
                    message = event.get("error", {}).get("message")
                    if message:
                        event_error_lines.append(str(message))
                elif kind == "result" and event.get("is_error"):
                    message = event.get("result")
                    if message:
                        event_error_lines.append(str(message))
                parser(event, state, lookup)
        finally:
            if turn_span is not None:
                await turn_span.__aexit__(None, None, None)

    await asyncio.gather(read_stdout(), read_stderr())
    await process.wait()

    if process.returncode != 0:
        agent = cmd[cmd.index("--") + 1] if cmd[0] == "fence" else cmd[0]
        error_lines = stderr_lines + event_error_lines
        raise RuntimeError(
            f"Agent CLI failed (exit {process.returncode}, cmd={agent}):\n"
            + "\n".join(error_lines)
        )


def _parse_claude_event(event: dict, state: TaskState, lookup: dict) -> None:
    event_type = event.get("type")
    if event_type == "assistant":
        message = event.get("message", {})
        for item in message.get("content", []):
            item_type = item.get("type")
            if item_type == "text":
                state.messages.append(
                    ChatMessageAssistant(content=item.get("text"), metadata=message)
                )
            elif item_type == "tool_use":
                lookup[item.get("id")] = item
    elif event_type == "user":
        message = event.get("message", {})
        for item in message.get("content", []):
            if item.get("type") == "tool_result":
                tool_use = lookup.get(item.get("tool_use_id"), {})
                state.messages.append(
                    ChatMessageTool(
                        content=_coerce_tool_content(item.get("content", "")),
                        function=tool_use.get("name"),
                        metadata={"tool_use": tool_use, "tool_result": item},
                    )
                )


def _coerce_tool_content(content):
    """Convert Claude tool_result content blocks to inspect-safe text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            else:
                try:
                    parts.append(json.dumps(block))
                except (TypeError, ValueError):
                    parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _parse_codex_event(event: dict, state: TaskState, lookup: dict) -> None:
    # https://github.com/openai/codex/blob/main/docs/exec.md#json-output-mode
    item = event.get("item", {})
    item_type = item.get("type")
    if item_type in ("reasoning", "agent_message"):
        state.messages.append(
            ChatMessageAssistant(content=item.get("text"), metadata=event)
        )
    elif item_type == "command_execution":
        state.messages.append(
            ChatMessageTool(
                content=item.get("aggregated_output"),
                function=item.get("command"),
                metadata=event,
            )
        )


@solver
def pi(base_url: Optional[str] = None, provider: str = "llama-swap") -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        work_dir = state.store.get("work_dir")
        if not work_dir:
            raise RuntimeError("pi() requires a setup that sets work_dir")

        env = os.environ.copy()

        # Dynamic provider config (below) must live inside work_dir, not the
        # system temp dir: the fenced `pi` subprocess runs in a filesystem
        # sandbox that gives it its own private /tmp, so a file written to
        # tempfile.mkdtemp()'s default location is invisible to it (silently
        # falls back to no matching model -- "Model ... not found"). work_dir
        # is the one path the sandbox shares with the host.
        cfg_dir = None

        effective_base_url = os.environ.get("PI_BASE_URL", base_url)
        host_base_url = effective_base_url
        if effective_base_url:
            effective_base_url, local_host = _sandbox_reachable_url(effective_base_url)
            if local_host:
                state.store.set("fence_extra_hosts", [local_host])
            # model.name includes inspect-ai's service-routing prefix (e.g.
            # "llama-cpp/strata-qwen3.8-iq2xs"), which the backend itself
            # doesn't recognize as a model id. service_model_name() strips
            # that prefix down to what the API actually expects.
            service_model_name = getattr(model.api, "service_model_name", None)
            model_id = service_model_name() if service_model_name else model.name
            input_modalities = await asyncio.to_thread(
                _llama_swap_input_modalities, host_base_url, model_id
            )
            transcript().info({"input_modalities": input_modalities})
            cfg_dir = tempfile.mkdtemp(prefix="pi-cfg-", dir=work_dir)
            models_json = {
                "providers": {
                    provider: {
                        "baseUrl": effective_base_url,
                        "api": "openai-completions",
                        "apiKey": "dummy",
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": False,
                        },
                        "models": [{"id": model_id, "input": input_modalities}],
                    }
                }
            }
            Path(cfg_dir, "models.json").write_text(json.dumps(models_json))
            env["PI_CODING_AGENT_DIR"] = cfg_dir
            model_arg = f"{provider}/{model_id}"
        else:
            model_arg = _pi_model_arg(model)
            routing = getattr(model, "model_args", {}).get("provider")
            if type(model.api).__name__ == "OpenRouterAPI":
                input_modalities = await asyncio.to_thread(
                    _openrouter_input_modalities, model.name
                )
                transcript().info({"input_modalities": input_modalities})
                entry = {"id": model.name}
                if input_modalities:
                    entry["input"] = input_modalities
                if routing:
                    entry["openRouterRouting"] = routing
                cfg_dir = tempfile.mkdtemp(prefix="pi-cfg-", dir=work_dir)
                models_json = {"providers": {"openrouter": {"models": [entry]}}}
                Path(cfg_dir, "models.json").write_text(json.dumps(models_json))
                env["PI_CODING_AGENT_DIR"] = cfg_dir

        cmd = [
            "pi",
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--model",
            model_arg,
        ]

        system_message = "\n\n".join(
            m.content for m in state.messages if m.role == "system"
        )
        if system_message:
            cmd.extend(["--append-system-prompt", system_message])

        cmd.append(state.input_text)

        try:
            await _run_agent_cli(
                _fence(cmd, state), env=env, cwd=work_dir, state=state, parser=_parse_pi_event
            )
        finally:
            # Remove it now, before the git_diff scorer runs over work_dir --
            # not via the generic cleanup solver, which only runs after scoring.
            _rm_tree(cfg_dir)
        return state

    return solve


def _pi_model_arg(model) -> str:
    api = getattr(model, "api", None)
    api_name = type(api).__name__.removesuffix("API").lower() if api else ""
    if not api_name:
        return model.name
    return f"{api_name}/{model.name}"


def _parse_pi_event(event: dict, state: TaskState, lookup: dict) -> None:
    event_type = event.get("type")

    if event_type == "message_end":
        message = event.get("message", {})
        if message.get("role") != "assistant":
            return
        for item in message.get("content", []) or []:
            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text") or ""
                if text:
                    state.messages.append(
                        ChatMessageAssistant(content=text, metadata=message)
                    )
            elif item_type == "thinking":
                thinking = item.get("thinking") or ""
                if thinking:
                    state.messages.append(
                        ChatMessageAssistant(
                            content=f"<thinking>{thinking}</thinking>",
                            metadata=message,
                        )
                    )
    elif event_type == "tool_execution_start":
        lookup[event.get("toolCallId")] = event

    elif event_type == "tool_execution_end":
        start = lookup.pop(event.get("toolCallId"), {})
        result = event.get("result")
        if not isinstance(result, str):
            try:
                result = json.dumps(result)
            except (TypeError, ValueError):
                result = str(result) if result is not None else ""
        state.messages.append(
            ChatMessageTool(
                content=result,
                function=event.get("toolName"),
                metadata={"start": start, "end": event},
            )
        )
