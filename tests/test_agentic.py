"""Tests for `agentic.py`.

These exercise the pure event parsers, the `pi()` solver's command/env
construction in both cloud and base_url modes, the `cleanup_workdir()`
hook, and the `copy_fixture()` setup + `git_diff()` scorer pair against a
real on-disk git repo. The agent CLI subprocess is always mocked — we
never spawn `pi`, `claude`, or `codex` from a test. Tests marked
`needs_sandbox` start real containers and are skipped unless podman is
running and the image is built (`just sandbox-build`).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

import agentic
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.solver import TaskState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sandbox_available() -> bool:
    if shutil.which("podman") is None:
        return False
    return (
        subprocess.run(
            ["podman", "image", "exists", agentic.SANDBOX_IMAGE], capture_output=True
        ).returncode
        == 0
    )


needs_sandbox = pytest.mark.skipif(
    not _sandbox_available(),
    reason="podman not running or sandbox image not built",
)


class StubState:
    """Tiny stand-in for `TaskState` for parser tests.

    The parsers only touch `state.messages.append(...)`, so anything with a
    `messages` list works.
    """

    def __init__(self) -> None:
        self.messages: list = []


def make_task_state(work_dir: str | None = None) -> TaskState:
    """Build a real `TaskState` and optionally seed `work_dir` in the store."""
    state = TaskState(
        model="mockllm/test-model",
        sample_id="test",
        epoch=0,
        input="do the thing",
        messages=[],
    )
    if work_dir is not None:
        state.store.set("work_dir", work_dir)
    return state


def run_solver(solver, state: TaskState) -> None:
    """Drive a Solver to completion synchronously."""
    asyncio.run(solver(state, generate=lambda *a, **kw: None))


# ---------------------------------------------------------------------------
# _pi_model_arg
# ---------------------------------------------------------------------------


class OpenRouterAPI:
    """Stub provider class — name matters: `_pi_model_arg` strips trailing
    `API` and lowercases the result, so this becomes `openrouter`."""


class AnthropicAPI:
    """Stub provider class — becomes `anthropic`."""


class _StubModel:
    def __init__(
        self, name: str, api: object | None, model_args: dict | None = None
    ) -> None:
        self.name = name
        self.api = api
        self.model_args = model_args or {}


def test_pi_model_arg_strips_api_suffix_openrouter():
    model = _StubModel("openai/gpt-4o-mini", OpenRouterAPI())
    assert agentic._pi_model_arg(model) == "openrouter/openai/gpt-4o-mini"


def test_pi_model_arg_strips_api_suffix_anthropic():
    model = _StubModel("claude-sonnet-4-5", AnthropicAPI())
    assert agentic._pi_model_arg(model) == "anthropic/claude-sonnet-4-5"


def test_pi_model_arg_falls_back_when_no_api():
    model = _StubModel("bare-model", None)
    assert agentic._pi_model_arg(model) == "bare-model"


# ---------------------------------------------------------------------------
# _parse_pi_event
# ---------------------------------------------------------------------------


def test_parse_pi_event_assistant_text_appends_message():
    state = StubState()
    event = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "hello world"}],
        },
    }
    agentic._parse_pi_event(event, state, {})
    assert len(state.messages) == 1
    assert isinstance(state.messages[0], ChatMessageAssistant)
    assert state.messages[0].text == "hello world"


def test_parse_pi_event_assistant_thinking_wrapped_in_tags():
    state = StubState()
    event = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "step 1, step 2"}],
        },
    }
    agentic._parse_pi_event(event, state, {})
    assert len(state.messages) == 1
    assert state.messages[0].text == "<thinking>step 1, step 2</thinking>"


def test_parse_pi_event_user_message_skipped():
    state = StubState()
    event = {
        "type": "message_end",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": "ignored"}],
        },
    }
    agentic._parse_pi_event(event, state, {})
    assert state.messages == []


def test_parse_pi_event_empty_text_skipped():
    state = StubState()
    event = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": ""}],
        },
    }
    agentic._parse_pi_event(event, state, {})
    assert state.messages == []


def test_parse_pi_event_tool_execution_pair_emits_tool_message():
    state = StubState()
    lookup: dict = {}
    agentic._parse_pi_event(
        {
            "type": "tool_execution_start",
            "toolCallId": "call-1",
            "toolName": "bash",
            "args": {"cmd": "ls"},
        },
        state,
        lookup,
    )
    assert lookup["call-1"]["toolName"] == "bash"
    assert state.messages == []  # nothing emitted yet

    agentic._parse_pi_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "call-1",
            "toolName": "bash",
            "result": "file1\nfile2",
            "isError": False,
        },
        state,
        lookup,
    )
    assert "call-1" not in lookup  # popped
    assert len(state.messages) == 1
    msg = state.messages[0]
    assert isinstance(msg, ChatMessageTool)
    assert msg.text == "file1\nfile2"
    assert msg.function == "bash"


def test_parse_pi_event_tool_result_dict_is_json_serialized():
    state = StubState()
    lookup: dict = {}
    agentic._parse_pi_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "call-99",
            "toolName": "read",
            "result": {"path": "/foo", "bytes": 42},
            "isError": False,
        },
        state,
        lookup,
    )
    msg = state.messages[0]
    assert json.loads(msg.text) == {"path": "/foo", "bytes": 42}


# ---------------------------------------------------------------------------
# _parse_codex_event
# ---------------------------------------------------------------------------


def test_parse_codex_event_reasoning_emits_assistant():
    state = StubState()
    agentic._parse_codex_event(
        {"item": {"type": "reasoning", "text": "thinking..."}}, state, {}
    )
    assert len(state.messages) == 1
    assert isinstance(state.messages[0], ChatMessageAssistant)
    assert state.messages[0].text == "thinking..."


def test_parse_codex_event_agent_message_emits_assistant():
    state = StubState()
    agentic._parse_codex_event(
        {"item": {"type": "agent_message", "text": "final answer"}}, state, {}
    )
    assert state.messages[0].text == "final answer"


def test_parse_codex_event_command_execution_emits_tool():
    state = StubState()
    agentic._parse_codex_event(
        {
            "item": {
                "type": "command_execution",
                "command": "ls -la",
                "aggregated_output": "drwx...",
            }
        },
        state,
        {},
    )
    assert isinstance(state.messages[0], ChatMessageTool)
    assert state.messages[0].text == "drwx..."
    assert state.messages[0].function == "ls -la"


# ---------------------------------------------------------------------------
# _parse_claude_event
# ---------------------------------------------------------------------------


def test_parse_claude_event_assistant_text():
    state = StubState()
    agentic._parse_claude_event(
        {
            "type": "assistant",
            "message": {
                "content": [{"type": "text", "text": "hi"}],
            },
        },
        state,
        {},
    )
    assert state.messages[0].text == "hi"


def test_parse_claude_event_tool_use_then_result_links_function_name():
    state = StubState()
    lookup: dict = {}
    agentic._parse_claude_event(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {}}
                ],
            },
        },
        state,
        lookup,
    )
    assert state.messages == []  # tool_use stashed, not emitted
    assert lookup["tu-1"]["name"] == "Bash"

    agentic._parse_claude_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-1",
                        "content": "ok",
                    }
                ],
            },
        },
        state,
        lookup,
    )
    assert len(state.messages) == 1
    assert isinstance(state.messages[0], ChatMessageTool)
    assert state.messages[0].function == "Bash"
    assert state.messages[0].text == "ok"


def test_parse_claude_event_tool_result_blocks_are_coerced_to_text():
    state = StubState()
    lookup: dict = {"tu-1": {"name": "WebFetch"}}
    agentic._parse_claude_event(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-1",
                        "content": [
                            {"type": "text", "text": "visible text"},
                            {
                                "type": "tool_reference",
                                "tool_use_id": "tu-nested",
                                "name": "fetch",
                            },
                        ],
                    }
                ],
            },
        },
        state,
        lookup,
    )

    msg = state.messages[0]
    assert isinstance(msg, ChatMessageTool)
    assert msg.function == "WebFetch"
    assert "visible text" in msg.text
    assert '"type": "tool_reference"' in msg.text


# ---------------------------------------------------------------------------
# pi() solver — cloud mode
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_cli(monkeypatch):
    """Replace `_run_agent_cli` with a recorder; return the capture dict."""
    captured: dict = {}

    async def fake_run_agent_cli(cmd, env, cwd, state, parser, mounts=()):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env)
        captured["cwd"] = cwd
        captured["mounts"] = list(mounts)
        cfg_dir = state.store.get("pi_cfg_dir")
        if cfg_dir and (Path(cfg_dir) / "models.json").exists():
            captured["models_json"] = json.loads(
                (Path(cfg_dir) / "models.json").read_text()
            )

    monkeypatch.setattr(agentic, "_run_agent_cli", fake_run_agent_cli)
    return captured


@pytest.fixture
def tmp_work_dir():
    """Materialize a fresh `work_dir` and clean it up after."""
    parent = tempfile.mkdtemp(prefix="agentic-test-")
    work_dir = os.path.join(parent, "work")
    os.makedirs(work_dir)
    yield work_dir
    shutil.rmtree(parent, ignore_errors=True)


def test_pi_solver_cloud_mode_forwards_provider_prefix(
    monkeypatch, captured_cli, tmp_work_dir
):
    monkeypatch.delenv("PI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    monkeypatch.setattr(agentic, "_openrouter_input_modalities", lambda model: [])
    monkeypatch.setattr(
        agentic,
        "get_model",
        lambda: _StubModel("openai/gpt-4o-mini", OpenRouterAPI()),
    )
    state = make_task_state(work_dir=tmp_work_dir)

    run_solver(agentic.pi(), state)

    cmd = captured_cli["cmd"]
    assert cmd[0] == "pi"
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "json"
    assert "--no-session" in cmd
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "openrouter/openai/gpt-4o-mini"
    assert cmd[-1] == "do the thing"
    # The container gets the one key this provider needs and nothing else
    # from the host environment.
    assert captured_cli["env"] == {
        "PI_CODING_AGENT_DIR": "/pi-cfg",
        "OPENROUTER_API_KEY": "sk-or-test",
    }
    assert captured_cli["mounts"] == [f"{state.store.get('pi_cfg_dir')}:/pi-cfg"]
    assert state.store.get("sandbox_hosts") == ["openrouter.ai"]


def test_pi_solver_openrouter_routing_config(monkeypatch, captured_cli, tmp_work_dir):
    monkeypatch.delenv("PI_BASE_URL", raising=False)
    monkeypatch.setattr(agentic, "_openrouter_input_modalities", lambda model: [])
    monkeypatch.setattr(
        agentic,
        "get_model",
        lambda: _StubModel(
            "qwen/qwen3.8-27b",
            OpenRouterAPI(),
            {"provider": {"order": ["venice/fp8"]}},
        ),
    )
    state = make_task_state(work_dir=tmp_work_dir)

    try:
        run_solver(agentic.pi(), state)

        assert captured_cli["cmd"][captured_cli["cmd"].index("--model") + 1] == (
            "openrouter/qwen/qwen3.8-27b"
        )
        model = captured_cli["models_json"]["providers"]["openrouter"]["models"][0]
        assert model == {
            "id": "qwen/qwen3.8-27b",
            "openRouterRouting": {"order": ["venice/fp8"]},
        }
    finally:
        shutil.rmtree(state.store.get("pi_cfg_dir"), ignore_errors=True)


def test_pi_solver_appends_system_prompt(monkeypatch, captured_cli, tmp_work_dir):
    monkeypatch.delenv("PI_BASE_URL", raising=False)
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("foo", AnthropicAPI()))
    state = make_task_state(work_dir=tmp_work_dir)
    state.messages.append(
        # role=system message that should flow into --append-system-prompt
        type("M", (), {"role": "system", "content": "Be terse."})()
    )

    run_solver(agentic.pi(), state)

    cmd = captured_cli["cmd"]
    assert "--append-system-prompt" in cmd
    assert cmd[cmd.index("--append-system-prompt") + 1] == "Be terse."


def test_pi_solver_raises_without_work_dir(monkeypatch, captured_cli):
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("foo", AnthropicAPI()))
    state = make_task_state(work_dir=None)
    with pytest.raises(RuntimeError, match="work_dir"):
        run_solver(agentic.pi(), state)


# ---------------------------------------------------------------------------
# pi() solver — base_url mode
# ---------------------------------------------------------------------------


def test_pi_solver_base_url_synthesizes_models_json(
    monkeypatch, captured_cli, tmp_work_dir
):
    monkeypatch.delenv("PI_BASE_URL", raising=False)
    monkeypatch.setattr(
        agentic, "get_model", lambda: _StubModel("qwen2.5-coder-7b", None)
    )
    state = make_task_state(work_dir=tmp_work_dir)

    try:
        run_solver(
            agentic.pi(base_url="http://localhost:8080/v1"),
            state,
        )

        # Command forces the llama-swap/<id> form
        cmd = captured_cli["cmd"]
        assert cmd[cmd.index("--model") + 1] == "llama-swap/qwen2.5-coder-7b"

        # A pi-cfg-* dir beside the work dir is mounted as pi's config dir,
        # and no API key is forwarded
        cfg_dir = state.store.get("pi_cfg_dir")
        assert os.path.basename(cfg_dir).startswith("pi-cfg-")
        assert os.path.dirname(cfg_dir) == os.path.dirname(tmp_work_dir)
        assert captured_cli["env"] == {"PI_CODING_AGENT_DIR": "/pi-cfg"}
        assert captured_cli["mounts"] == [f"{cfg_dir}:/pi-cfg"]

        # And that dir contains the right models.json. Loopback is rewritten
        # to the host gateway, which is how a container reaches the host, and
        # allowed through the proxy.
        models_json = captured_cli["models_json"]
        provider_cfg = models_json["providers"]["llama-swap"]
        assert provider_cfg["baseUrl"] == "http://host.containers.internal:8080/v1"
        assert state.store.get("sandbox_local") == ["host.containers.internal:8080"]
        assert provider_cfg["api"] == "openai-completions"
        assert provider_cfg["compat"] == {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
        }
        assert provider_cfg["models"] == [
            {"id": "qwen2.5-coder-7b", "input": ["text"]}
        ]
    finally:
        shutil.rmtree(state.store.get("pi_cfg_dir"), ignore_errors=True)


def test_pi_solver_base_url_from_env_var_overrides_default(
    monkeypatch, captured_cli, tmp_work_dir
):
    monkeypatch.setenv("PI_BASE_URL", "http://env-host:9000/v1")
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("model-x", None))
    state = make_task_state(work_dir=tmp_work_dir)

    try:
        # No base_url in code — env var alone should activate base_url mode
        run_solver(agentic.pi(), state)
        models_json = captured_cli["models_json"]
        assert (
            models_json["providers"]["llama-swap"]["baseUrl"]
            == "http://env-host:9000/v1"
        )
    finally:
        cfg_dir = state.store.get("pi_cfg_dir")
        if cfg_dir:
            shutil.rmtree(cfg_dir, ignore_errors=True)


def test_pi_solver_env_var_overrides_constructor(
    monkeypatch, captured_cli, tmp_work_dir
):
    monkeypatch.setenv("PI_BASE_URL", "http://env-wins:9000/v1")
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("model-x", None))
    state = make_task_state(work_dir=tmp_work_dir)

    try:
        run_solver(
            agentic.pi(base_url="http://constructor-loses:8080/v1"),
            state,
        )
        models_json = captured_cli["models_json"]
        assert (
            models_json["providers"]["llama-swap"]["baseUrl"]
            == "http://env-wins:9000/v1"
        )
    finally:
        cfg_dir = state.store.get("pi_cfg_dir")
        if cfg_dir:
            shutil.rmtree(cfg_dir, ignore_errors=True)


def test_pi_solver_custom_provider_name(monkeypatch, captured_cli, tmp_work_dir):
    monkeypatch.delenv("PI_BASE_URL", raising=False)
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("local-model", None))
    state = make_task_state(work_dir=tmp_work_dir)

    try:
        run_solver(
            agentic.pi(base_url="http://localhost:8080/v1", provider="vllm-prod"),
            state,
        )
        cmd = captured_cli["cmd"]
        assert cmd[cmd.index("--model") + 1] == "vllm-prod/local-model"
        assert "vllm-prod" in captured_cli["models_json"]["providers"]
    finally:
        cfg_dir = state.store.get("pi_cfg_dir")
        if cfg_dir:
            shutil.rmtree(cfg_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# cleanup_workdir()
# ---------------------------------------------------------------------------


def test_cleanup_workdir_removes_work_dir_parent_and_pi_cfg_dir():
    parent = tempfile.mkdtemp(prefix="agentic-cleanup-")
    work_dir = os.path.join(parent, "work")
    os.makedirs(work_dir)
    cfg_dir = tempfile.mkdtemp(prefix="pi-cfg-")

    state = make_task_state(work_dir=work_dir)
    state.store.set("pi_cfg_dir", cfg_dir)

    asyncio.run(agentic.cleanup_workdir()(state))

    assert not os.path.exists(parent)
    assert not os.path.exists(cfg_dir)


def test_cleanup_workdir_handles_missing_dirs_gracefully():
    state = make_task_state(work_dir="/nonexistent/path/to/nowhere")
    state.store.set("pi_cfg_dir", "/also/nonexistent")
    # Should not raise
    asyncio.run(agentic.cleanup_workdir()(state))


def test_cleanup_workdir_no_pi_cfg_dir_only_removes_workdir():
    parent = tempfile.mkdtemp(prefix="agentic-cleanup-")
    work_dir = os.path.join(parent, "work")
    os.makedirs(work_dir)
    state = make_task_state(work_dir=work_dir)

    asyncio.run(agentic.cleanup_workdir()(state))

    assert not os.path.exists(parent)


def test_capture_files_reads_requested_files(tmp_path):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True)
    (work_dir / "answer.csv").write_text("period,value\nJan,1\n")

    captured = agentic.capture_files(str(work_dir), ["answer.csv", "missing.csv"])

    assert captured["answer.csv"] == "period,value\nJan,1\n"
    assert captured["missing.csv"] is None


def test_capture_files_ignores_symlinks_out_of_work_dir(tmp_path):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("host file\n")
    (work_dir / "answer.csv").symlink_to(secret)
    (work_dir / "inside.csv").symlink_to(work_dir / "real.csv")
    (work_dir / "real.csv").write_text("ok\n")

    captured = agentic.capture_files(
        str(work_dir), ["answer.csv", "inside.csv", "../secret.txt"]
    )

    assert captured["answer.csv"] is None
    assert captured["../secret.txt"] is None
    assert captured["inside.csv"] == "ok\n"


# ---------------------------------------------------------------------------
# sandbox settings
# ---------------------------------------------------------------------------


def test_sandbox_settings_merge_project_eval_and_solver_hosts(tmp_path):
    override = tmp_path / "sandbox.json"
    override.write_text(
        json.dumps({"allowedDomains": ["osm.example"], "deniedDomains": ["github.com"]})
    )
    state = make_task_state(work_dir=str(tmp_path))
    state.store.set("sandbox_config", str(override))
    agentic.allow_hosts(state, "api.anthropic.com")
    agentic.allow_hosts(state, "192.168.0.5:1112", local=True)

    settings = agentic._sandbox_settings(state)

    base = json.loads(agentic.SANDBOX_CONFIG.read_text())["allowedDomains"]
    assert settings["allowedDomains"] == [*base, "osm.example", "api.anthropic.com"]
    assert settings["deniedDomains"] == ["github.com"]
    assert settings["allowedLocal"] == ["192.168.0.5:1112"]


def test_claude_code_forwards_only_the_oauth_token(
    monkeypatch, captured_cli, tmp_work_dir
):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("AGENTIC_USE_API_KEY", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("claude-x", None))
    state = make_task_state(work_dir=tmp_work_dir)

    run_solver(agentic.claude_code(), state)

    assert captured_cli["env"] == {"CLAUDE_CODE_OAUTH_TOKEN": "oauth-test"}
    assert state.store.get("sandbox_hosts") == ["api.anthropic.com"]


def test_claude_code_requires_a_credential(monkeypatch, captured_cli, tmp_work_dir):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("AGENTIC_USE_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("claude-x", None))
    state = make_task_state(work_dir=tmp_work_dir)

    with pytest.raises(RuntimeError, match="setup-token"):
        run_solver(agentic.claude_code(), state)


def _codex_auth(refresh: str, account: str = "acct-1") -> str:
    return json.dumps({"tokens": {"refresh_token": refresh, "account_id": account}})


def test_codex_uses_a_copy_of_the_chatgpt_login_and_returns_refreshes(
    monkeypatch, tmp_path, tmp_work_dir
):
    host_auth = tmp_path / "auth.json"
    host_auth.write_text(_codex_auth("old"))
    monkeypatch.setattr(agentic, "CODEX_AUTH", host_auth)
    monkeypatch.delenv("AGENTIC_USE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    monkeypatch.setattr(agentic, "get_model", lambda: _StubModel("gpt-x", None))
    seen = {}

    async def fake_run_agent_cli(cmd, env, cwd, state, parser, mounts=()):
        seen["env"] = dict(env)
        home = Path(mounts[0].split(":")[0])
        seen["mount"] = mounts[0]
        assert json.loads((home / "auth.json").read_text()) == json.loads(
            _codex_auth("old")
        )
        (home / "auth.json").write_text(_codex_auth("refreshed"))

    monkeypatch.setattr(agentic, "_run_agent_cli", fake_run_agent_cli)
    state = make_task_state(work_dir=tmp_work_dir)

    run_solver(agentic.codex(), state)

    assert seen["env"] == {}
    assert seen["mount"].endswith(":/home/agent/.codex")
    assert host_auth.read_text() == _codex_auth("refreshed")
    assert not Path(seen["mount"].split(":")[0], "auth.json").exists()
    assert "chatgpt.com" in state.store.get("sandbox_hosts")


def test_codex_auth_is_not_returned_when_tampered(monkeypatch, tmp_path):
    host_auth = tmp_path / "auth.json"
    original = _codex_auth("old")
    host_auth.write_text(original)
    monkeypatch.setattr(agentic, "CODEX_AUTH", host_auth)
    copy = tmp_path / "copy.json"

    for bad in ("not json", _codex_auth("x", account="someone-else"), "{}"):
        copy.write_text(bad)
        agentic._return_codex_auth(copy, original)
        assert host_auth.read_text() == original

    copy.unlink()
    copy.symlink_to(tmp_path / "elsewhere.json")
    (tmp_path / "elsewhere.json").write_text(_codex_auth("via-symlink"))
    agentic._return_codex_auth(copy, original)
    assert host_auth.read_text() == original


# ---------------------------------------------------------------------------
# copy_fixture() + git_diff() integration
# ---------------------------------------------------------------------------


@needs_sandbox
def test_copy_fixture_and_git_diff_capture_modifications(tmp_path):
    # Build a tiny fixture
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "hello.txt").write_text("original\n")

    state = make_task_state(work_dir=None)
    setup = agentic.copy_fixture(fixture)
    asyncio.run(setup(state, generate=lambda *a, **kw: None))

    work_dir = state.store.get("work_dir")
    assert work_dir is not None
    assert os.path.exists(os.path.join(work_dir, "hello.txt"))
    assert os.path.exists(os.path.join(work_dir, ".git"))

    # Simulate the agent modifying a file and creating a new one
    Path(work_dir, "hello.txt").write_text("modified\n")
    Path(work_dir, "new.txt").write_text("created by agent\n")

    # git_diff() reads work_dir directly, so it must score before cleanup
    # deletes it — inspect-ai runs cleanup after scoring, not before.
    score = asyncio.run(agentic.git_diff()(state, target=None))
    assert score.value == "C"
    assert "modified" in score.explanation
    assert "new.txt" in score.explanation
    assert "hello.txt" in score.explanation

    asyncio.run(agentic.cleanup_workdir()(state))
    assert not os.path.exists(work_dir), "cleanup should remove the work_dir"


def test_git_diff_returns_incorrect_when_work_dir_missing():
    state = make_task_state(work_dir=None)
    score = asyncio.run(agentic.git_diff()(state, target=None))
    assert score.value == "I"
    assert "work_dir missing" in score.explanation


def _site_state() -> TaskState:
    return TaskState(
        model="mockllm/test-model",
        sample_id="test",
        epoch=0,
        input="visit {url}",
        messages=[],
    )


def test_serve_site_copies_site_out_of_the_work_dir(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("hello from fixture\n")

    state = _site_state()
    asyncio.run(agentic.serve_site(site)(state, generate=lambda *a, **kw: None))

    work_dir = state.store.get("work_dir")
    site_dir = state.store.get("site_dir")
    assert state.input_text == f"visit http://127.0.0.1:{agentic.SITE_PORT}/"
    assert os.path.exists(os.path.join(work_dir, ".git"))
    assert Path(site_dir, "index.html").read_text() == "hello from fixture\n"
    assert not Path(site_dir).is_relative_to(work_dir)

    asyncio.run(agentic.cleanup_workdir()(state))
    assert not os.path.exists(os.path.dirname(work_dir))


@needs_sandbox
def test_serve_site_archive_is_reachable_only_inside_the_sandbox(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("hello from archive\n")
    archive = tmp_path / "site.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(site, arcname="site")

    state = _site_state()
    asyncio.run(
        agentic.serve_site_archive(archive)(state, generate=lambda *a, **kw: None)
    )
    url = state.input_text.removeprefix("visit ")
    work_dir = state.store.get("work_dir")

    try:
        rc, out = asyncio.run(
            agentic.run_sandboxed(
                state, "curl", "-s", "--retry", "5", "--retry-connrefused", url
            )
        )
        assert (rc, out) == (0, "hello from archive\n")
        rc, out = asyncio.run(agentic.run_sandboxed(state, "ls", "/"))
        assert "site" not in out.split()
    finally:
        asyncio.run(agentic.cleanup_workdir()(state))
    assert not os.path.exists(os.path.dirname(work_dir))


@needs_sandbox
def test_sandbox_blocks_hosts_off_the_allowlist_and_hides_the_host(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "README").write_text("starter\n")
    state = make_task_state(work_dir=None)
    asyncio.run(agentic.copy_fixture(fixture)(state, generate=lambda *a, **kw: None))

    script = (
        "curl -s -o /dev/null -w '%{http_code} ' https://pypi.org/simple/; "
        "curl -s -o /dev/null -w '%{http_code} ' https://example.com/; "
        "curl -s -o /dev/null --noproxy '*' -m 5 https://example.com/ "
        "|| echo -n 'direct-failed '; "
        "echo \"key=[$OPENAI_API_KEY]\"; ls /Users 2>&1 | head -1; id -un"
    )
    try:
        rc, out = asyncio.run(agentic.run_sandboxed(state, "bash", "-c", script))
        assert out.startswith("200 000 direct-failed key=[]"), out
        assert "No such file" in out
        assert out.strip().endswith("agent")
        score = asyncio.run(agentic.blocked_requests()(state, target=None))
        assert score.metadata["blocked"] == {"example.com": 1}
    finally:
        asyncio.run(agentic.cleanup_workdir()(state))
