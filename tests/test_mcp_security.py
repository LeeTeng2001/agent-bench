import importlib
from pathlib import Path

import pytest


def load_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str = "tests"):
    monkeypatch.setenv("AGENTBENCH_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("AGENTBENCH_WRITE_MODE", mode)
    monkeypatch.setenv("AGENTBENCH_TOOL_EVENTS", str(tmp_path / "events.jsonl"))
    import agentbench.mcp_server as server

    return importlib.reload(server)


def test_path_escape_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = load_server(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        server._path("../outside")


def test_test_phase_blocks_source_write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = load_server(monkeypatch, tmp_path)
    with pytest.raises(PermissionError, match="only modify"):
        server._assert_writable(tmp_path / "src" / "app.py")


def test_frozen_file_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    test_file = tmp_path / "tests" / "test_app.py"
    test_file.parent.mkdir()
    test_file.write_text("def test_x(): pass\n")
    import hashlib

    digest = hashlib.sha256(test_file.read_bytes()).hexdigest()
    monkeypatch.setenv("AGENTBENCH_FROZEN_FILES", '{"tests/test_app.py": "' + digest + '"}')
    server = load_server(monkeypatch, tmp_path, "code")
    with pytest.raises(PermissionError, match="frozen"):
        server._assert_writable(test_file)
