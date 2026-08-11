import os
from pathlib import Path

from typer.testing import CliRunner

from agentbench.cli import _format_stream_event, _test_gate_failure, app
from agentbench.models import RunResult, SdkName, TerminationReason


def test_cli_loads_environment_from_dotenv(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DOTENV_TEST_API_KEY", raising=False)
    (tmp_path / ".env").write_text("DOTENV_TEST_API_KEY=from-dotenv\n")

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert os.environ["DOTENV_TEST_API_KEY"] == "from-dotenv"


def test_dotenv_does_not_override_exported_value(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DOTENV_PRECEDENCE_KEY", "from-shell")
    (tmp_path / ".env").write_text("DOTENV_PRECEDENCE_KEY=from-dotenv\n")

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert os.environ["DOTENV_PRECEDENCE_KEY"] == "from-shell"


def test_run_fails_fast_when_model_credential_is_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MISSING_TEST_API_KEY", raising=False)
    models = tmp_path / "models.yaml"
    models.write_text(
        "controlled:\n"
        "  name: controlled\n"
        "  model: test-model\n"
        "  api_key_env: MISSING_TEST_API_KEY\n"
    )
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--repo",
            "https://github.com/example/repo",
            "--issue",
            "1",
            "--sdk",
            "langgraph",
            "--models",
            str(models),
            "--model",
            "controlled",
        ],
    )
    assert result.exit_code == 2
    assert "MISSING_TEST_API_KEY" in result.output


def test_report_infers_legacy_test_gate_failure(tmp_path: Path) -> None:
    (tmp_path / "generated-tests.patch").write_text("")
    (tmp_path / "generated-test-0.json").write_text('{"returncode": 0}\n')
    (tmp_path / "tool-events.jsonl").write_text(
        '{"tool":"search","ok":false,"error":"FileNotFoundError"}\n'
    )
    result = RunResult(
        run_id="legacy",
        sdk=SdkName.LANGGRAPH,
        repo_url="https://github.com/example/repo",
        issue=1,
        base_sha="abc",
        termination_reason=TerminationReason.INVALID_GENERATED_TEST,
        success=False,
        artifact_dir=tmp_path,
    )

    diagnostic = _test_gate_failure(result)

    assert diagnostic is not None
    assert "did not create or modify" in diagnostic
    assert "test suite still passed" in diagnostic
    assert "search: FileNotFoundError" in diagnostic


def test_formats_live_tool_and_command_progress() -> None:
    tool_line = _format_stream_event(
        {
            "timestamp": 0.0,
            "phase": "test",
            "tool": "read_file",
            "ok": True,
            "path": "command.go",
            "duration_seconds": 0.25,
        }
    )
    command_line = _format_stream_event(
        {
            "timestamp": "2026-08-11T10:20:30Z",
            "phase": "baseline",
            "kind": "command_started",
            "data": {"argv": ["go", "test", "./..."]},
        }
    )

    assert tool_line is not None and "tool read_file ok path=command.go" in tool_line
    assert command_line == "10:20:30 [baseline] command started: go test ./..."
