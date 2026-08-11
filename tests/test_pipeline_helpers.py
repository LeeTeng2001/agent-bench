from pathlib import Path

from agentbench.models import CommandResult, RunRequest
from agentbench.pipeline import PipelineRunner


def test_test_file_detection() -> None:
    assert PipelineRunner._is_test_file("tests/test_widget.py")
    assert PipelineRunner._is_test_file("pkg/widget_test.py")
    assert not PipelineRunner._is_test_file("src/widget.py")
    assert PipelineRunner._is_test_file("internal/widget_test.go")


def test_go_defaults(tmp_path: Path) -> None:
    (tmp_path / "go.mod").write_text("module example.com/demo\n")
    request = RunRequest(
        repo_url="https://github.com/example/demo",
        issue=1,
        sdk="scripted",
        model_profile={"name": "fake", "model": "fake", "api_key_env": None},
    )
    setup, tests = PipelineRunner()._commands(request, tmp_path)
    assert setup[0].argv == ["go", "mod", "download"]
    assert tests[0].argv == ["go", "test", "./..."]
    assert PipelineRunner._default_image(tmp_path) == "golang:1.25-bookworm"


def test_freeze_and_integrity(tmp_path: Path) -> None:
    path = tmp_path / "tests" / "test_x.py"
    path.parent.mkdir()
    path.write_text("one")
    frozen = PipelineRunner._freeze(tmp_path, ["tests/test_x.py"])
    assert PipelineRunner._frozen_intact(tmp_path, frozen)
    path.write_text("two")
    assert not PipelineRunner._frozen_intact(tmp_path, frozen)


def test_test_gate_explains_missing_nonpassing_test() -> None:
    reasons = PipelineRunner._test_gate_reasons(
        [],
        [
            CommandResult(
                argv=["go", "test", "./..."],
                returncode=0,
                stdout="ok",
                stderr="",
                duration_seconds=0.1,
            )
        ],
    )

    assert reasons == [
        "The agent did not create or modify a recognized test file.",
        "The test suite still passed; a regression test must fail before implementation.",
    ]
