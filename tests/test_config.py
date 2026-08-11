from pathlib import Path

import pytest

from agentbench.config import load_model_profile, load_suite


def test_load_model_profile(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("demo:\n  name: demo\n  model: example\n")
    profile = load_model_profile(path, "demo")
    assert profile.name == "demo"
    assert profile.protocol == "openai"


def test_missing_model_profile(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("demo: {}\n")
    with pytest.raises(ValueError, match="not found"):
        load_model_profile(path, "missing")


def test_example_suite_is_schema_valid() -> None:
    suite = load_suite(Path("benchmarks/suite.example.yaml"))
    assert suite.version == 1
    assert suite.cases[0].test_commands[0].network is False
