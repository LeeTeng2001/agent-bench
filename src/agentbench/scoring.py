from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from pydantic import BaseModel

from .models import RunResult, SdkName


class Score(BaseModel):
    sdk: SdkName
    correctness: float
    efficiency: float
    reliability: float
    total: float


def _relative_score(value: float, best: float) -> float:
    if value <= 0:
        return 1.0 if best <= 0 else 0.0
    return min(1.0, best / value)


def score_results(results: Iterable[RunResult]) -> list[Score]:
    items = list(results)
    grouped: dict[SdkName, list[RunResult]] = defaultdict(list)
    for result in items:
        grouped[result.sdk].append(result)
    if not items:
        return []
    best_cost = min((r.usage.cost_usd for r in items if r.usage.cost_usd > 0), default=0)
    best_tokens = min(
        (
            r.usage.input_tokens + r.usage.output_tokens
            for r in items
            if r.usage.input_tokens + r.usage.output_tokens > 0
        ),
        default=0,
    )
    best_wall = min(r.wall_seconds for r in items)
    best_turns = min((r.usage.turns for r in items if r.usage.turns > 0), default=0)
    best_tools = min((r.tool_calls for r in items if r.tool_calls > 0), default=0)
    scores = []
    for sdk, runs in grouped.items():
        components = []
        for run in runs:
            hidden = 1.0 if run.hidden_tests_passed is True else 0.0
            if run.hidden_tests_passed is None:
                hidden = 1.0 if run.success else 0.0
            correctness = (
                hidden * 50
                + float(run.regression_passed) * 15
                + float(run.generated_test_valid) * 5
            )
            efficiency = (
                _relative_score(run.usage.cost_usd, best_cost) * 8
                + _relative_score(run.usage.input_tokens + run.usage.output_tokens, best_tokens) * 4
                + _relative_score(run.wall_seconds, best_wall) * 4
                + _relative_score(run.usage.turns, best_turns) * 2
                + _relative_score(run.tool_calls, best_tools) * 2
            )
            reliability = (
                float(
                    run.termination_reason.value in {"success", "test_failure", "budget_exhausted"}
                )
                * 4
                + float((run.artifact_dir / "events.jsonl").exists()) * 2
                + float((run.artifact_dir / "state.json").exists()) * 2
                + float(run.failed_tool_calls == 0) * 2
            )
            components.append((correctness, efficiency, reliability))
        correctness = sum(x[0] for x in components) / len(components)
        efficiency = sum(x[1] for x in components) / len(components)
        reliability = sum(x[2] for x in components) / len(components)
        scores.append(
            Score(
                sdk=sdk,
                correctness=round(correctness, 3),
                efficiency=round(efficiency, 3),
                reliability=round(reliability, 3),
                total=round(correctness + efficiency + reliability, 3),
            )
        )
    return sorted(scores, key=lambda score: score.total, reverse=True)
