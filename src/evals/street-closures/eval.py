import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState

from geo_similarity import compare_geojson
from geo_thumbnail import thumbnail_data_uri
from agentic import (
    capture_files,
    claude_code,
    cleanup_workdir,
    blocked_requests,
    codex,
    copy_fixture,
    git_diff,
    pi,
    require_solver,
)

__all__ = ["claude_code", "codex", "pi", "street_closures"]

HERE = Path(__file__).parent
OUTPUT = "closures.geojson"
REFERENCE_GEOJSON = HERE / "reference.geojson"
MATCH_TOLERANCE_M = 25.0

PROMPT = """\
`mpd-closures.txt` is a Metropolitan Police Department (DC) notice listing
streets that will be posted Emergency No Parking or closed for the National
Independence Day Parade and fireworks.

Convert only the street closures that run from 4:00 a.m. to 12:00 a.m. to a
GeoJSON FeatureCollection named `closures.geojson` in the current directory.
Ignore the Emergency No Parking section and the closures that start at
1:00 p.m. Use OpenStreetMap data (Nominatim, Overpass, or similar) to geocode
each closure. Each feature should be the stretch of street that is closed, as a
LineString or MultiLineString, with these properties:

- name: the closure text from the notice
- hours: the time window from the notice, e.g. "4:00 a.m. - 12:00 a.m."

Include every one of those closures. Be polite to OSM's public servers (identify
yourself in the User-Agent, at most one request per second).
"""


@scorer(metrics=[])
def closures_geojson() -> Scorer:
    """Keeps the agent's raw GeoJSON in the explanation so the dashboard can
    draw it on a map."""
    async def score(state: TaskState, target: Target) -> Score:
        work_dir = state.store.get("work_dir")
        raw = capture_files(work_dir, [OUTPUT])[OUTPUT] if work_dir else None
        return Score(value="C" if raw else "I", explanation=raw or "")

    return score


@scorer(metrics=[mean()])
def geojson_similarity() -> Scorer:
    """F1 of the agent's lines against the hand-checked reference GeoJSON, with
    a tolerance for how far a line may stray and still count as matching."""
    async def score(state: TaskState, target: Target) -> Score:
        work_dir = state.store.get("work_dir")
        raw = capture_files(work_dir, [OUTPUT])[OUTPUT] if work_dir else None
        try:
            agent = json.loads(raw or "")
        except ValueError:
            return Score(value=0, explanation="No valid GeoJSON to compare")

        reference = json.loads(REFERENCE_GEOJSON.read_text())
        r = compare_geojson(agent, reference, MATCH_TOLERANCE_M)
        explanation = (
            f"Found {r['recall']:.0%} of the reference lines. "
            f"{r['precision']:.0%} of the agent's lines are on the reference "
            f"(within {MATCH_TOLERANCE_M:.0f} m)"
        )
        return Score(value=r["f1"], explanation=explanation, metadata={"similarity": r})

    return score



@scorer(metrics=[])
def closures_thumbnail() -> Scorer:
    """A small JPEG of the agent's lines on a basemap, as a data URI in
    the explanation, for the dashboard table."""
    async def score(state: TaskState, target: Target) -> Score:
        work_dir = state.store.get("work_dir")
        raw = capture_files(work_dir, [OUTPUT])[OUTPUT] if work_dir else None
        try:
            agent = json.loads(raw or "")
        except ValueError:
            agent = None
        return Score(value="C", explanation=thumbnail_data_uri(agent))

    return score


@task
def street_closures() -> Task:
    return Task(
        dataset=MemoryDataset([Sample(input=PROMPT)]),
        setup=copy_fixture(HERE / "fixture", sandbox_config=HERE / "sandbox.json"),
        solver=require_solver(),
        cleanup=cleanup_workdir(),
        scorer=[git_diff(), geojson_similarity(), closures_geojson(), closures_thumbnail(), blocked_requests()],
    )
