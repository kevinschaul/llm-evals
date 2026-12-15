# llm-evals

Because we should all have our own set of LLM evals. [Blog post](https://kschaul.com/post/2025/04/10/2025-04-10-your-own-llm-evals/)

[Explore my leaderboard](https://kschaul.com/llm-evals/)

## Installation

```
brew install just gitleaks podman
just install
```

Agentic evals run coding agents in containers, so those also need (once):
```
podman machine init --volume /private/var/folders:/private/var/folders
podman machine start
just sandbox-build
```

## Running the evals

Run every active eval against every active model:
```
uv run python run_evals.py
```

Narrow to one model, one eval, or both:
```
uv run python run_evals.py --model anthropic/claude-sonnet-5
uv run python run_evals.py --eval political-bias
uv run python run_evals.py --model anthropic/claude-sonnet-5 --eval political-bias
```

Pairs that already have a result are skipped automatically; add `--force` to rerun them anyway. Add `--dry-run` to see what would run without running it. See `uv run python run_evals.py --help` for all options (including `--solver` for agentic evals, and `--list` to see the active evals/models).

### Agentic evals

These run a coding agent (Claude Code, Codex or pi) in a podman container that sees only a temp work dir, one credential and an allowlist of domains. The podman machine has to be running (`podman machine start` after a reboot).

```
uv run python run_evals.py --eval street-closures --model anthropic/claude-haiku-5-5 --solver claude_code
uv run python run_evals.py --eval street-closures --model openai/gpt-5.6-luna --solver codex
uv run python run_evals.py --eval street-closures --model openrouter/deepseek/deepseek-v4-flash --solver pi
```

Each solver needs its credential on the host:

- `claude_code`: `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token` (uses your subscription). `AGENTIC_USE_API_KEY=1` bills `ANTHROPIC_API_KEY` instead.
- `codex`: a ChatGPT login from `codex login`. `AGENTIC_USE_API_KEY=1` bills `OPENAI_API_KEY` instead.
- `pi`: the provider's key, e.g. `OPENROUTER_API_KEY`.

For a local model on an OpenAI-compatible server, point pi at it and name the model with a `mockllm/` placeholder:
```
PI_BASE_URL=http://box.local:1112/v1 uv run python run_evals.py --eval street-closures --model mockllm/qwen4-35b-iq4xs --solver pi
```

Handy extras:

- `just sandbox-build` rebuilds the image (after editing `sandbox/`, or to bump the pinned CLI versions)
- `just sandbox-clean` removes containers left by an interrupted run
- `AGENTIC_TIMEOUT=7200` raises the one-hour cap on an agent run (seconds)
- Allowed domains live in `sandbox.json`; an eval can add or deny more with its own file (see `src/evals/street-closures/sandbox.json`)

More detail on how the sandbox works is in `CLAUDE.md`.

To view the dashboard (the version published at [https://kschaul.com/llm-evals/](https://kschaul.com/llm-evals/)):
```
just dev
```

