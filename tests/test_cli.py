import os
from pathlib import Path

from typer.testing import CliRunner

from agentbench.cli import app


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
