from pathlib import Path

from agentbench import mcp_server


async def test_search_falls_back_when_ripgrep_is_unavailable(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "source.go").write_text("package demo\n\nfunc findNeedle() {}\n")
    monkeypatch.setattr(mcp_server, "WORKSPACE", tmp_path)
    monkeypatch.setattr(mcp_server, "EVENT_PATH", tmp_path / "tool-events.jsonl")
    monkeypatch.setattr(mcp_server.shutil, "which", lambda executable: None)

    result = await mcp_server.search(r"func findNeedle", ".")

    assert "source.go:3:func findNeedle() {}" in result
