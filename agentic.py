"""Helpers for evals that run external coding-agent CLIs in temp work dirs."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import shutil
import socket
import sys
import tarfile
import tempfile
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from typing import Optional

from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    get_model,
)
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import Solver, TaskState, Generate, solver
from inspect_ai.util import span


SANDBOX_CONFIG = Path(__file__).parent / "sandbox.json"
SANDBOX_IMAGE = os.environ.get("AGENTIC_IMAGE", "llm-evals-agent")
AGENT_TIMEOUT = float(os.environ.get("AGENTIC_TIMEOUT", "3600"))
CONTAINER_HOME = "/home/agent"
CONTAINER_WORK = "/work"
SITE_PORT = 8765
HOST_GATEWAY = "host.containers.internal"
# The host user maps to the image's `agent` user, so files in the mounted
# work dir stay owned by you and the agent never runs as root.
_USER = ("--userns=keep-id:uid=1000,gid=1000", "--user", "1000:1000")
_LOCKDOWN = ("--cap-drop=ALL", "--security-opt", "no-new-privileges")


def _run_dir() -> str:
    # realpath because macOS hands out /var/folders/..., a symlink; the podman
    # VM shares it under its real /private/var/folders path.
    return os.path.realpath(tempfile.mkdtemp(prefix="agentic-eval-"))


def allow_hosts(state: TaskState, *hosts: str, local: bool = False) -> None:
    """Let this sample's containers reach extra hosts. Must be called before
    the first container starts. `local=True` takes "host:port" entries that
    may resolve to private addresses (a model server on the LAN or the host)."""
    key = "sandbox_local" if local else "sandbox_hosts"
    state.store.set(key, [*(state.store.get(key) or []), *hosts])


def _sandbox_settings(state: TaskState) -> dict:
    """The project's sandbox.json, plus the eval's own (its allowedDomains and
    deniedDomains are added), plus whatever the solver asked for."""
    settings = json.loads(SANDBOX_CONFIG.read_text())
    allowed = list(settings.get("allowedDomains", []))
    denied = list(settings.get("deniedDomains", []))
    override = state.store.get("sandbox_config")
    if override:
        extra = json.loads(Path(override).read_text())
        allowed += extra.get("allowedDomains", [])
        denied += extra.get("deniedDomains", [])
    return {
        "allowedDomains": [*allowed, *(state.store.get("sandbox_hosts") or [])],
        "deniedDomains": denied,
        "allowedLocal": state.store.get("sandbox_local") or [],
    }


def _reachable_url(state: TaskState, url: str) -> str:
    """Rewrite a host-side URL (a local model server, a test fake) so a
    container can reach it through the proxy, and allow it. Loopback becomes
    the host gateway; LAN names become IPs, since containers can't resolve
    mDNS names like box.local."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    private = True
    if host in ("localhost", "127.0.0.1", "::1"):
        host = HOST_GATEWAY
    else:
        try:
            address = socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
            private = not ipaddress.ip_address(address).is_global
            if private:
                host = address
        except socket.gaierror:
            pass
    allow_hosts(state, f"{host}:{port}", local=private)
    netloc = host + (f":{parts.port}" if parts.port else "")
    return urlunsplit(parts._replace(netloc=netloc))


async def _podman(*args: str, check: bool = True) -> str:
    rc, out, err = await _run("podman", *args)
    if rc != 0 and check:
        raise RuntimeError(
            f"podman {args[0]} failed:\n{err.decode(errors='replace')}\n"
            "Is the podman machine running (`podman machine start`) and the "
            "image built (`just sandbox-build`)?"
        )
    return out.decode(errors="replace").strip()


def _sandbox_id(state: TaskState) -> str:
    run_id = state.store.get("sandbox_id")
    if not run_id:
        run_id = uuid.uuid4().hex[:10]
        state.store.set("sandbox_id", run_id)
    return run_id


async def _ensure_network(state: TaskState) -> dict:
    """Start this sample's internal network and its egress proxy, once. The
    network has no route out, so the proxy's allowlist is the only way to
    reach anything."""
    sandbox = state.store.get("sandbox")
    if sandbox:
        return sandbox
    run_id = _sandbox_id(state)
    network = f"llm-evals-{run_id}"
    proxy = f"llm-evals-proxy-{run_id}"
    label = ("--label", f"llm-evals={run_id}")
    await _podman("network", "create", "--internal", "--disable-dns", *label, network)
    site_dir = state.store.get("site_dir")
    await _podman(
        "run",
        "-d",
        "--name",
        proxy,
        *label,
        *_USER,
        *_LOCKDOWN,
        "--network",
        f"{network},podman",
        "-e",
        "PROXY_CONFIG=" + json.dumps(_sandbox_settings(state)),
        "-e",
        f"SITE_PORT={SITE_PORT}",
        *(["-v", f"{site_dir}:/site:ro"] if site_dir else []),
        "--entrypoint",
        "python3",
        SANDBOX_IMAGE,
        "/opt/sandbox/proxy.py",
    )
    proxy_ip = await _podman(
        "inspect",
        "-f",
        '{{(index .NetworkSettings.Networks "%s").IPAddress}}' % network,
        proxy,
    )
    sandbox = {"network": network, "proxy": proxy, "proxy_ip": proxy_ip}
    state.store.set("sandbox", sandbox)
    return sandbox


async def _container(
    state: TaskState,
    cmd: list[str],
    env: dict[str, str] | None = None,
    mounts: tuple[str, ...] | list[str] = (),
    network: bool = True,
) -> tuple[list[str], dict[str, str], str]:
    """Build a `podman run` for a command in the work dir. The container sees
    the work dir, `mounts`, and `env` and nothing else of the host. Returns
    the argv, the environment to launch podman with (env values are passed by
    name so secrets stay off the command line), and the container's name."""
    run_id = _sandbox_id(state)
    name = f"llm-evals-run-{run_id}-{uuid.uuid4().hex[:6]}"
    env = dict(env or {})
    mounts = list(mounts)
    net = "none"
    if network:
        sandbox = await _ensure_network(state)
        net = sandbox["network"]
        proxy = f"http://{sandbox['proxy_ip']}:3128"
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env[key] = proxy
        env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1,::1"
        if state.store.get("site_dir"):
            env["SITE_FORWARD"] = f"{sandbox['proxy_ip']}:{SITE_PORT}"
            env["SITE_PORT"] = str(SITE_PORT)
    for skill in state.store.get("skills") or []:
        for parent in (".claude/skills", ".agents/skills"):
            mounts.append(
                f"{skill}:{CONTAINER_HOME}/{parent}/{os.path.basename(skill)}:ro"
            )
    argv = [
        "podman",
        "run",
        "--rm",
        "--init",
        "--name",
        name,
        "--label",
        f"llm-evals={run_id}",
        *_USER,
        *_LOCKDOWN,
        "--pids-limit",
        "4096",
        "--network",
        net,
        "-v",
        f"{state.store.get('work_dir')}:{CONTAINER_WORK}",
        "-w",
        CONTAINER_WORK,
        *(arg for mount in mounts for arg in ("-v", mount)),
        *(arg for key in env for arg in ("-e", key)),
        SANDBOX_IMAGE,
        *cmd,
    ]
    return argv, {**os.environ, **env}, name


async def run_sandboxed(
    state: TaskState, *cmd: str, timeout: float = 180
) -> tuple[int, str]:
    """Run a command in the work dir inside a container, e.g. to build the
    agent's output from a scorer. It gets the sample's network allowlist but
    no credentials. Returns (returncode, combined output)."""
    argv, env, name = await _container(state, list(cmd))
    process = await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError:
        await _podman("kill", name, check=False)
        await process.wait()
        return 124, f"timed out after {timeout}s"
    return process.returncode or 0, out.decode(errors="replace")


async def _run(
    *cmd: str, cwd: Optional[str] = None, env: Optional[dict[str, str]] = None
) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        env=env,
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
            tmpdir = _run_dir()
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
    src_dir: str | Path,
    sandbox_config: str | Path | None = None,
    skills: tuple[str | Path, ...] | list[str | Path] = (),
) -> Solver:
    """Copy a fixture into a fresh work dir. `sandbox_config` is a JSON file
    whose allowedDomains/deniedDomains are added to the project's sandbox.json
    for this eval. `skills` are skill directories on the host to make
    available to the agent (containers don't see your installed skills)."""
    src_path = Path(src_dir)

    @solver
    def setup() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            tmpdir = _run_dir()
            work_dir = os.path.join(tmpdir, "work")
            async with span("copy_fixture"):
                transcript().info(f"Copying fixture {src_path} -> {work_dir}")
                shutil.copytree(src_path, work_dir)
                await git_init_commit(work_dir)
                copied = []
                for skill in skills:
                    skill = Path(skill).expanduser().resolve()
                    dest = os.path.join(tmpdir, "skills", skill.name)
                    shutil.copytree(skill, dest)
                    copied.append(dest)
                state.store.set("skills", copied)
            state.store.set("work_dir", work_dir)
            await _record_base(state, work_dir)
            if sandbox_config:
                state.store.set("sandbox_config", str(sandbox_config))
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
            tmpdir = _run_dir()
            shutil.copytree(site_path, os.path.join(tmpdir, "site"))
            return await _serve_site_dir(state, Path(tmpdir, "site"), tmpdir)

        return solve

    return setup()


def serve_site_archive(archive_path: str | Path, site_dir: str = "site") -> Solver:
    archive = Path(archive_path)

    @solver
    def setup() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            if not archive.exists():
                raise RuntimeError(f"site archive not found: {archive}")
            tmpdir = _run_dir()
            with tarfile.open(archive) as tar:
                if sys.version_info >= (3, 12):
                    tar.extractall(tmpdir, filter="data")
                else:
                    tar.extractall(tmpdir)
            return await _serve_site_dir(state, Path(tmpdir, site_dir), tmpdir)

        return solve

    return setup()


async def _serve_site_dir(state: TaskState, site_path: Path, tmpdir: str) -> TaskState:
    """The site is served from the sample's proxy container and forwarded to
    127.0.0.1:SITE_PORT inside the agent's container, so the agent sees a
    local URL without the site's files being on its filesystem and nothing
    listens on the host."""
    work_dir = os.path.join(tmpdir, "work")
    os.makedirs(work_dir)
    async with span("serve_site"):
        await git_init_commit(work_dir)
        url = f"http://127.0.0.1:{SITE_PORT}/"
        transcript().info(f"Serving {site_path} at {url} inside the sandbox")
    state.store.set("work_dir", work_dir)
    state.store.set("site_dir", str(site_path))
    await _record_base(state, work_dir)
    state._input = state.input_text.replace("{url}", url)
    return state


def _rm_tree(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


def safe_path(work_dir: str | Path, name: str) -> Path | None:
    """An agent-written file to read from the host, or None if it is missing
    or resolves outside work_dir. Always go through this: the agent controls
    the work dir and can leave a symlink that points at one of your files."""
    root = Path(work_dir).resolve()
    path = (root / name).resolve()
    if not path.is_file() or not path.is_relative_to(root):
        return None
    return path


def capture_files(work_dir: str, names: list[str]) -> dict[str, str | None]:
    """Read named files (relative to work_dir) for use in a scorer.

    Call this from a scorer, not cleanup: cleanup runs after scoring
    (inspect-ai calls it once all solvers and scorers have finished for the
    sample), so work_dir is still live at score time but gone by cleanup.
    """
    captured = {}
    for name in names:
        path = safe_path(work_dir, name)
        captured[name] = path.read_text(errors="replace") if path else None
    return captured


def cleanup_workdir():
    """Remove the sample's containers, network and temp dirs. Runs after
    scoring, so scorers that need the agent's output must read
    state.store["work_dir"] directly (e.g. via capture_files) rather than
    relying on this to stash it first."""

    async def cleanup(state: TaskState) -> None:
        loop = asyncio.get_event_loop()

        run_id = state.store.get("sandbox_id")
        if run_id:
            ids = await _podman(
                "ps", "-aq", "--filter", f"label=llm-evals={run_id}", check=False
            )
            if ids:
                await _podman("rm", "-f", *ids.split(), check=False)
            await _podman("network", "rm", "-f", f"llm-evals-{run_id}", check=False)

        work_dir = state.store.get("work_dir")
        if work_dir and os.path.exists(work_dir):
            tmpdir = os.path.dirname(work_dir)
            await loop.run_in_executor(None, _rm_tree, tmpdir)

        pi_cfg_dir = state.store.get("pi_cfg_dir")
        if pi_cfg_dir:
            await loop.run_in_executor(None, _rm_tree, pi_cfg_dir)

    return cleanup


_DENIED = re.compile(r"^DENY (\S+):\d+$", re.M)


@scorer(metrics=[])
def blocked_requests() -> Scorer:
    """Lists the hosts the sandbox denied the agent, one per line as
    `host xN`, so you can tell whether a URL that should be valid was blocked."""

    async def score(state: TaskState, target: Target) -> Score:
        sandbox = state.store.get("sandbox")
        counts: dict[str, int] = {}
        if sandbox:
            log = await _podman("logs", sandbox["proxy"], check=False)
            for host in _DENIED.findall(log):
                counts[host] = counts.get(host, 0) + 1
        lines = [f"{h} x{n}" for h, n in sorted(counts.items(), key=lambda kv: -kv[1])]
        return Score(value="C", explanation="\n".join(lines), metadata={"blocked": counts})

    return score


_DIFF = (
    "git add -N . >/dev/null 2>&1; "
    'exec git --no-pager diff --no-ext-diff --no-textconv "$@"'
)


@scorer(metrics=[])
def git_diff() -> Scorer:
    """Diffs the work dir against the commit the agent started from. Runs in
    a container with no network: the agent controls the repo's git config, and
    git will run commands named there (filters, fsmonitor, diff drivers)."""

    async def score(state: TaskState, target: Target) -> Score:
        work_dir = state.store.get("work_dir")
        if not work_dir or not os.path.exists(work_dir):
            return Score(value="I", explanation="(work_dir missing at score time)")

        base = state.store.get("base_commit")
        argv, env, _ = await _container(
            state, ["sh", "-c", _DIFF, "sh", *([base] if base else [])], network=False
        )
        rc, out, err = await _run(*argv, env=env)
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

        # The container gets one credential. Default is the subscription, via
        # a long-lived token from `claude setup-token` (the login in the macOS
        # keychain isn't visible in a container); AGENTIC_USE_API_KEY=1 bills
        # ANTHROPIC_API_KEY instead.
        env = {}
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        if base_url:
            env["ANTHROPIC_BASE_URL"] = _reachable_url(state, base_url)
            keys = ["ANTHROPIC_AUTH_TOKEN"]
        else:
            allow_hosts(state, "api.anthropic.com")
            keys = ["CLAUDE_CODE_OAUTH_TOKEN"]
        if os.environ.get("AGENTIC_USE_API_KEY"):
            keys = ["ANTHROPIC_API_KEY"]
        if not os.environ.get(keys[0]):
            raise RuntimeError(
                f"claude_code() needs {keys[0]} in the environment. Run "
                "`claude setup-token` and export CLAUDE_CODE_OAUTH_TOKEN to use "
                "your subscription, or set AGENTIC_USE_API_KEY=1 to bill "
                "ANTHROPIC_API_KEY."
            )
        env[keys[0]] = os.environ[keys[0]]

        await _run_agent_cli(
            cmd,
            env=env,
            cwd=work_dir,
            state=state,
            parser=_parse_claude_event,
        )
        return state

    return solve


CODEX_AUTH = Path.home() / ".codex" / "auth.json"


def _codex_account(text: str) -> str | None:
    try:
        tokens = json.loads(text)["tokens"]
        return tokens["account_id"] if tokens["refresh_token"] else None
    except (ValueError, KeyError, TypeError):
        return None


def _return_codex_auth(copy: Path, original: str) -> None:
    """Codex may refresh its ChatGPT token during a run, which invalidates the
    old one, so put the container's copy back or the host login breaks. Only
    a regular file for the same account is accepted, since the agent could
    have written anything there, and only if the host's own file hasn't
    changed in the meantime."""
    if copy.is_symlink() or not copy.is_file():
        return
    if not CODEX_AUTH.is_file() or CODEX_AUTH.read_text() != original:
        return
    text = copy.read_text(errors="replace")
    account = _codex_account(text)
    if text == original or not account or account != _codex_account(original):
        return
    tmp = CODEX_AUTH.with_name("auth.json.eval-tmp")
    tmp.touch(mode=0o600)
    tmp.write_text(text)
    os.replace(tmp, CODEX_AUTH)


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

        # The container's ~/.codex is a fresh dir holding at most a copy of
        # your ChatGPT login, not your config, history or plugins.
        codex_home = Path(os.path.dirname(work_dir), "codex-home")
        codex_home.mkdir(exist_ok=True)
        for skill in state.store.get("skills") or []:
            shutil.copytree(
                skill, codex_home / "skills" / os.path.basename(skill), dirs_exist_ok=True
            )

        # Default is the ChatGPT plan login; AGENTIC_USE_API_KEY=1 bills
        # OPENAI_API_KEY instead.
        env = {}
        auth = None
        base_url = os.environ.get("OPENAI_BASE_URL")
        if is_openrouter:
            allow_hosts(state, "openrouter.ai")
            env["OPENROUTER_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "")
            cmd += [
                "-c",
                "model_provider=openrouter",
                "-c",
                'model_providers.openrouter={name="OpenRouter",'
                'base_url="https://openrouter.ai/api/v1",env_key="OPENROUTER_API_KEY"}',
            ]
        elif base_url or os.environ.get("AGENTIC_USE_API_KEY"):
            if base_url:
                cmd += ["-c", f'openai_base_url="{_reachable_url(state, base_url)}"']
            else:
                allow_hosts(state, "api.openai.com")
            key = os.environ.get("OPENAI_API_KEY", "")
            env.update(OPENAI_API_KEY=key, CODEX_API_KEY=key)
        else:
            if not CODEX_AUTH.is_file():
                raise RuntimeError(
                    f"codex() needs a ChatGPT login at {CODEX_AUTH} (run `codex "
                    "login`), or set AGENTIC_USE_API_KEY=1 to bill OPENAI_API_KEY."
                )
            allow_hosts(state, "chatgpt.com", "auth.openai.com", "api.openai.com")
            auth = CODEX_AUTH.read_text()
            copy = codex_home / "auth.json"
            copy.touch(mode=0o600)
            copy.write_text(auth)
        cmd.append(state.input_text)

        try:
            await _run_agent_cli(
                cmd,
                env=env,
                cwd=work_dir,
                state=state,
                parser=_parse_codex_event,
                mounts=[f"{codex_home}:{CONTAINER_HOME}/.codex"],
            )
        finally:
            if auth is not None:
                _return_codex_auth(codex_home / "auth.json", auth)
                (codex_home / "auth.json").unlink(missing_ok=True)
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


async def _run_agent_cli(cmd, env, cwd, state, parser, mounts=()) -> None:
    """Run an agent CLI in a container over the work dir (`cwd`), feeding its
    JSON event stream to `parser`. `env` and `mounts` are all it gets from the
    host besides the work dir."""
    argv, podman_env, name = await _container(state, cmd, env, mounts)
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=podman_env,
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

    try:
        await asyncio.wait_for(
            asyncio.gather(read_stdout(), read_stderr()), AGENT_TIMEOUT
        )
    except asyncio.TimeoutError:
        await _podman("kill", name, check=False)
        await process.wait()
        raise RuntimeError(
            f"Agent CLI timed out after {AGENT_TIMEOUT:.0f}s (cmd={cmd[0]}); "
            "raise AGENTIC_TIMEOUT to allow longer runs"
        )
    await process.wait()

    if process.returncode != 0:
        error_lines = stderr_lines + event_error_lines
        raise RuntimeError(
            f"Agent CLI failed (exit {process.returncode}, cmd={cmd[0]}):\n"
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

        # pi's config dir is a fresh one beside the work dir, mounted into the
        # container, so nothing in ~/.pi/agent is read or touched and the
        # config never shows up in the agent's diff.
        run_dir = os.path.dirname(work_dir)
        cfg_dir = tempfile.mkdtemp(prefix="pi-cfg-", dir=run_dir)
        state.store.set("pi_cfg_dir", cfg_dir)
        env = {"PI_CODING_AGENT_DIR": "/pi-cfg"}

        effective_base_url = os.environ.get("PI_BASE_URL", base_url)
        host_base_url = effective_base_url
        if effective_base_url:
            effective_base_url = _reachable_url(state, effective_base_url)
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
            model_arg = f"{provider}/{model_id}"
        else:
            model_arg = _pi_model_arg(model)
            api_name = model_arg.split("/", 1)[0]
            key_name, host = _PI_PROVIDERS.get(api_name, (None, None))
            if not key_name:
                raise RuntimeError(
                    f"pi() doesn't know which API key and host {api_name!r} "
                    "needs; add it to _PI_PROVIDERS in agentic.py"
                )
            allow_hosts(state, host)
            env[key_name] = os.environ.get(key_name, "")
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
                models_json = {"providers": {"openrouter": {"models": [entry]}}}
                Path(cfg_dir, "models.json").write_text(json.dumps(models_json))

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

        await _run_agent_cli(
            cmd,
            env=env,
            cwd=work_dir,
            state=state,
            parser=_parse_pi_event,
            mounts=[f"{cfg_dir}:/pi-cfg"],
        )
        return state

    return solve


# pi provider name -> (API key env var, API host)
_PI_PROVIDERS = {
    "openrouter": ("OPENROUTER_API_KEY", "openrouter.ai"),
    "anthropic": ("ANTHROPIC_API_KEY", "api.anthropic.com"),
    "openai": ("OPENAI_API_KEY", "api.openai.com"),
    "google": ("GEMINI_API_KEY", "generativelanguage.googleapis.com"),
    "mistral": ("MISTRAL_API_KEY", "api.mistral.ai"),
}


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
