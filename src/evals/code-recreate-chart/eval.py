import base64
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState

from agentic import (
    claude_code,
    cleanup_workdir,
    codex,
    copy_fixture,
    git_diff,
    pi,
    require_solver,
    run_sandboxed,
    safe_path,
)

__all__ = ["claude_code", "codex", "pi", "code_recreate_chart"]

HERE = Path(__file__).parent
SHOT_SCRAPER_SKILL = Path.home() / ".agents" / "skills" / "shot-scraper"

PROMPT = """\
`target.png` is a screenshot of a chart. `data.json` has the data behind it.

This is a React + D3 project started from a jump-start Chart component
(`src/components/Chart/index.js`). Fill in that component so the page renders
a chart that matches the screenshot, using the data in `data.json`. Use the shot-scraper skill to screenshot the
page and check your work against the target.
"""


SHOOT = """\
npx vite --host 127.0.0.1 --port 8799 --strictPort >/dev/null 2>&1 &
server=$!
for i in $(seq 1 30); do
  curl -s http://127.0.0.1:8799/ >/dev/null && break
  sleep 1
done
uvx shot-scraper shot http://127.0.0.1:8799/ -w 698 -h 276 --wait 2500 -o .chart-shot.png
status=$?
kill $server
exit $status
"""


@scorer(metrics=[mean()])
def chart_page() -> Scorer:
    """Starts the agent's dev server and screenshots the page at the target's
    size, keeping the PNG as a data URI for the dashboard."""

    async def score(state: TaskState, target: Target) -> Score:
        work_dir = Path(state.store.get("work_dir"))
        if not (work_dir / "node_modules" / "vite").exists():
            await run_sandboxed(state, "npm", "install", timeout=300)
        rc, out = await run_sandboxed(state, "bash", "-c", SHOOT, timeout=180)
        shot = safe_path(work_dir, ".chart-shot.png")
        if rc != 0 or not shot:
            return Score(value=0, explanation="", metadata={"screenshot_output": out[-2000:]})
        png = base64.b64encode(shot.read_bytes()).decode()
        return Score(value=1, explanation=f"data:image/png;base64,{png}")

    return score


@task
def code_recreate_chart() -> Task:
    return Task(
        dataset=MemoryDataset([Sample(input=PROMPT)]),
        setup=copy_fixture(HERE / "fixture", skills=[SHOT_SCRAPER_SKILL]),
        solver=require_solver(),
        cleanup=cleanup_workdir(),
        scorer=[git_diff(), chart_page()],
    )
