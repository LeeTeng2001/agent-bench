from pathlib import Path

from agentbench.models import RunResult, SdkName, TerminationReason, Usage
from agentbench.scoring import score_results


def result(sdk: SdkName, success: bool, cost: float, tokens: int, wall: float) -> RunResult:
    return RunResult(
        run_id=sdk.value,
        sdk=sdk,
        repo_url="https://github.com/a/b",
        issue=1,
        base_sha="a" * 40,
        termination_reason=TerminationReason.SUCCESS if success else TerminationReason.TEST_FAILURE,
        success=success,
        generated_test_valid=True,
        regression_passed=success,
        hidden_tests_passed=success,
        usage=Usage(input_tokens=tokens, cost_usd=cost, turns=2),
        wall_seconds=wall,
        tool_calls=3,
        artifact_dir=Path("/nonexistent"),
    )


def test_correctness_dominates_efficiency() -> None:
    passing = result(SdkName.LANGGRAPH, True, 2.0, 1000, 10)
    failing = result(SdkName.GOOGLE_ADK, False, 0.1, 10, 1)
    scores = score_results([passing, failing])
    assert scores[0].sdk == SdkName.LANGGRAPH
    assert scores[0].correctness == 70
